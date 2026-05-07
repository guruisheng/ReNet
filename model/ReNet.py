import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch import nn, Tensor
from transformers.activations import ACT2FN
from typing import Tuple




class PositionalEncoder(nn.Module):
    
    def __init__(self, dropout=0.1, max_seq_len=5000, d_model=512, batch_first=True):
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(p=dropout)
        self.batch_first = batch_first
        if not batch_first:
            raise ValueError("PositionalEncoder in this model assumes batch_first=True")
        self.time_dim = 1
        position = torch.arange(max_seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_seq_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        seq_len = x.size(self.time_dim)
        if seq_len > self.pe.size(0):
            raise ValueError(f"Input sequence length ({seq_len}) exceeds max_seq_len ({self.pe.size(0)})")
        x = x + self.pe[:seq_len, :]
        return self.dropout(x)


def build_mlp(in_dim, out_dim, num_layers, hidden_dim=None, activation_fn_class=nn.ReLU):
    
    if num_layers == 0: return nn.Identity()
    if num_layers == 1: return nn.Linear(in_dim, out_dim)
    if hidden_dim is None:
        hidden_dim = max(in_dim // 2, out_dim)
        if num_layers > 2: hidden_dim = max(hidden_dim, out_dim * 2)
        hidden_dim = max(hidden_dim, 1)
    layers = []
    current_dim = in_dim
    for i in range(num_layers - 1):
        layers.append(nn.Linear(current_dim, hidden_dim))
        layers.append(activation_fn_class())
        current_dim = hidden_dim
    layers.append(nn.Linear(current_dim, out_dim))
    return nn.Sequential(*layers)


class MlpExpert(nn.Module):
    
    def __init__(self, hidden_size, intermediate_size, hidden_act="silu"):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class MoEGate(nn.Module):
    def __init__(self, hidden_size, num_experts, top_k, aux_loss_alpha=0.01, seq_aux=True):
        super().__init__()
        self.top_k = top_k
        self.n_routed_experts = num_experts
        self.alpha = aux_loss_alpha
        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, hidden_size)))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, hidden_states):
        batch_size, num_tokens, h_dim = hidden_states.shape
        
        hidden_states_flat = hidden_states.reshape(-1, h_dim)
        logits = F.linear(hidden_states_flat.float(), self.weight)
        scores = logits.softmax(dim=-1)
        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
        if self.top_k > 1:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)

        aux_loss = torch.tensor(0.0, device=hidden_states.device, dtype=hidden_states.dtype)
        if self.training and self.alpha > 0.0:
            
            mask_ce = F.one_hot(topk_idx.view(-1), num_classes=self.n_routed_experts)
            ce = mask_ce.float().mean(0)
            Pi = scores.mean(0)
            fi = ce * self.n_routed_experts
            aux_loss = (Pi * fi).sum() * self.alpha
        return topk_idx, topk_weight, aux_loss


class AddAuxiliaryLoss(torch.autograd.Function):
    
    @staticmethod
    def forward(ctx, x, loss):
        ctx.required_aux_loss = loss.requires_grad
        return x

    @staticmethod
    def backward(ctx, grad_output):
        grad_loss = torch.ones(1, dtype=grad_output.dtype, device=grad_output.device) if ctx.required_aux_loss else None
        return grad_output, grad_loss


class MoELayer(nn.Module):
    def __init__(self, hidden_size, moe_intermediate_size, n_routed_experts, n_shared_experts, num_experts_per_tok,
                 **kwargs):
        super().__init__()
        self.num_experts_per_tok = num_experts_per_tok
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts

        self.routed_experts = nn.ModuleList(
            [MlpExpert(hidden_size, moe_intermediate_size) for _ in range(n_routed_experts)])
        self.gate = MoEGate(hidden_size, n_routed_experts, num_experts_per_tok, **kwargs)

        if self.n_shared_experts is not None and self.n_shared_experts > 0:
            shared_intermediate_size = moe_intermediate_size * self.n_shared_experts
            self.shared_experts = MlpExpert(hidden_size=hidden_size, intermediate_size=shared_intermediate_size)

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        identity = hidden_states
        batch_size, num_tokens, h_dim = hidden_states.shape
        
        hidden_states_flat = hidden_states.reshape(-1, h_dim)

        topk_idx, topk_weight, aux_loss = self.gate(hidden_states)

        final_hidden_states = torch.zeros_like(hidden_states_flat)
        flat_hidden_states = hidden_states_flat.repeat_interleave(self.num_experts_per_tok, dim=0)
        
        flat_topk_idx = topk_idx.view(-1)
        expert_outputs = torch.empty_like(flat_hidden_states)

        for i, expert in enumerate(self.routed_experts):
            token_mask = (flat_topk_idx == i)
            tokens_for_expert = flat_hidden_states[token_mask]

            if tokens_for_expert.numel() > 0:
                expert_outputs[token_mask] = expert(tokens_for_expert)

        
        expert_outputs = expert_outputs.view(-1, self.num_experts_per_tok, h_dim)
        weighted_expert_outputs = expert_outputs * topk_weight.unsqueeze(-1)

        final_hidden_states = weighted_expert_outputs.sum(dim=1)

        
        final_hidden_states = final_hidden_states.reshape(hidden_states.shape)

        if self.n_shared_experts is not None and self.n_shared_experts > 0:
            final_hidden_states = final_hidden_states + self.shared_experts(identity)

        return final_hidden_states, aux_loss




class ReNet(nn.Module):

    def __init__(
            self, input_plane, seq_len, trans_layers, trans_emb_size, n_heads, args,
            global_moe_intermediate_size, global_moe_n_routed_experts, global_moe_n_shared_experts, global_moe_num_experts_per_tok,
            task_moe_cls_intermediate_size, task_moe_cls_n_routed_experts, task_moe_cls_n_shared_experts, task_moe_cls_num_experts_per_tok,
            task_moe_thr_intermediate_size, task_moe_thr_n_routed_experts, task_moe_thr_n_shared_experts, task_moe_thr_num_experts_per_tok,
            task_moe_xeff_intermediate_size, task_moe_xeff_n_routed_experts, task_moe_xeff_n_shared_experts, task_moe_xeff_num_experts_per_tok,
            aux_loss_alpha=0.01, input_size=1, trans_hidden_dim=64,
            head_cls_mlp_head_layers=2, head_thr_mlp_head_layers=2, head_xeff_mlp_head_layers=2,
            transformer_activation_fn_class=nn.ReLU,
            mlp_activation_fn_class=nn.ReLU,  
            mlp_activation_fn_node_threshold_reg = nn.ReLU,  
            mlp_activation_fn_node_xeff_reg = nn.ReLU):
        super(ReNet, self).__init__()
        
        self.dim_val = trans_emb_size

        self.encoder_input_layer = nn.Linear(input_size, self.dim_val)
        self.positional_encoding_layer = PositionalEncoder(
            d_model=self.dim_val, dropout=args.dropout if hasattr(args, 'dropout') else 0.1,
            max_seq_len=seq_len, batch_first=True)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.dim_val, nhead=n_heads, dim_feedforward=trans_hidden_dim,
            dropout=args.dropout if hasattr(args, 'dropout') else 0.1,
            activation=transformer_activation_fn_class(), batch_first=True, norm_first=False)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=trans_layers)

        self.time_attention_layer = nn.Linear(self.dim_val, 1)

        global_moe_kwargs = {
            'hidden_size': self.dim_val, 'moe_intermediate_size': global_moe_intermediate_size,
            'n_routed_experts': global_moe_n_routed_experts, 'n_shared_experts': global_moe_n_shared_experts,
            'num_experts_per_tok': global_moe_num_experts_per_tok, 'aux_loss_alpha': aux_loss_alpha,
            'seq_aux': True}
        task_moe_cls_kwargs = {
            'hidden_size': self.dim_val, 'moe_intermediate_size': task_moe_cls_intermediate_size,
            'n_routed_experts': task_moe_cls_n_routed_experts, 'n_shared_experts': task_moe_cls_n_shared_experts,
            'num_experts_per_tok': task_moe_cls_num_experts_per_tok, 'aux_loss_alpha': aux_loss_alpha,
            'seq_aux': True}
        task_moe_thr_kwargs = {
            'hidden_size': self.dim_val, 'moe_intermediate_size': task_moe_thr_intermediate_size,
            'n_routed_experts': task_moe_thr_n_routed_experts, 'n_shared_experts': task_moe_thr_n_shared_experts,
            'num_experts_per_tok': task_moe_thr_num_experts_per_tok, 'aux_loss_alpha': aux_loss_alpha,
            'seq_aux': True}
        task_moe_xeff_kwargs = {
            'hidden_size': self.dim_val, 'moe_intermediate_size': task_moe_xeff_intermediate_size,
            'n_routed_experts': task_moe_xeff_n_routed_experts, 'n_shared_experts': task_moe_xeff_n_shared_experts,
            'num_experts_per_tok': task_moe_xeff_num_experts_per_tok, 'aux_loss_alpha': aux_loss_alpha,
            'seq_aux': True}
        self.global_moe = MoELayer(**global_moe_kwargs)
        self.task_moe_cls = MoELayer(**task_moe_cls_kwargs)
        self.task_moe_thr = MoELayer(**task_moe_thr_kwargs)
        self.task_moe_xeff = MoELayer(**task_moe_xeff_kwargs)

        self.m_att_cls = nn.Linear(self.dim_val, 1)
        self.m_att_thr = nn.Linear(self.dim_val, 1)
        self.m_att_xeff = nn.Linear(self.dim_val, 1)

        
        self.head_cls = build_mlp(self.dim_val, 2, head_cls_mlp_head_layers, activation_fn_class=mlp_activation_fn_class)
        self.head_thr = build_mlp(self.dim_val, 1, head_thr_mlp_head_layers, activation_fn_class=mlp_activation_fn_node_threshold_reg)
        self.head_xeff = build_mlp(self.dim_val, 1, head_xeff_mlp_head_layers, activation_fn_class=mlp_activation_fn_node_xeff_reg)


    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for handling batches of nodes.

        Args:
            x (torch.Tensor): Input tensor with shape (batch_size, K, time_steps),
                              where batch_size is the number of nodes, K is the
                              number of sampled trajectories, and time_steps is
                              the sequence length.

        Returns:
            A tuple containing:
            - logits_cls (torch.Tensor): Classification logits for each node.
            - values_thr (torch.Tensor): Regression values for threshold for each node.
            - values_xeff (torch.Tensor): Regression values for x_eff for each node.
        """
        
        
        batch_size, K, time_steps = x.size()

        x_reshaped = x.view(batch_size * K, time_steps, 1)

        src = self.encoder_input_layer(x_reshaped)
        src = self.positional_encoding_layer(src)
        transformer_output = self.encoder(src=src)  

        time_att_scores = self.time_attention_layer(transformer_output)
        time_att_weights = nn.Softmax(dim=1)(time_att_scores)
        
        pooled_embeddings = torch.sum(transformer_output * time_att_weights, dim=1)

        moe_input = pooled_embeddings.view(batch_size, K, self.dim_val).transpose(0, 1)

        
        global_features, global_aux_loss = self.global_moe(moe_input)
        cls_features, cls_aux_loss = self.task_moe_cls(moe_input)
        thr_features, thr_aux_loss = self.task_moe_thr(moe_input)
        xeff_features, xeff_aux_loss = self.task_moe_xeff(moe_input)

        
        cls_input_before_traj_pool = global_features + cls_features
        thr_input_before_traj_pool = global_features + thr_features
        xeff_input_before_traj_pool = global_features + xeff_features

        
        att_scores_cls = self.m_att_cls(cls_input_before_traj_pool)
        att_weights_cls = nn.Softmax(dim=0)(att_scores_cls)  
        
        fused_embedding_cls = torch.sum(cls_input_before_traj_pool * att_weights_cls, dim=0)

        att_scores_thr = self.m_att_thr(thr_input_before_traj_pool)
        att_weights_thr = nn.Softmax(dim=0)(att_scores_thr)
        fused_embedding_thr = torch.sum(thr_input_before_traj_pool * att_weights_thr, dim=0)

        att_scores_xeff = self.m_att_xeff(xeff_input_before_traj_pool)
        att_weights_xeff = nn.Softmax(dim=0)(att_scores_xeff)
        fused_embedding_xeff = torch.sum(xeff_input_before_traj_pool * att_weights_xeff, dim=0)

        logits_cls = self.head_cls(fused_embedding_cls)      
        values_thr = self.head_thr(fused_embedding_thr)      
        values_xeff = self.head_xeff(fused_embedding_xeff)    

        
        if self.training:
            total_aux_loss = global_aux_loss + cls_aux_loss + thr_aux_loss + xeff_aux_loss
            logits_cls = AddAuxiliaryLoss.apply(logits_cls, total_aux_loss)

        return logits_cls, values_thr, values_xeff