"""Memory-efficient forward for Sompote MultiheadAttentionLoRA.

Uses SDPA only when weights are not requested; otherwise upstream is unchanged.
Boolean MHA masks use True=blocked; SDPA uses True=allowed.
"""
import torch
import torch.nn.functional as F


def install():
    from lora_layers import MultiheadAttentionLoRA
    original = MultiheadAttentionLoRA.forward

    def forward(self, query, key, value, key_padding_mask=None, need_weights=False,
                attn_mask=None, average_attn_weights=True, is_causal=False):
        if need_weights or is_causal:
            return original(self, query, key, value, key_padding_mask=key_padding_mask,
                            need_weights=need_weights, attn_mask=attn_mask,
                            average_attn_weights=average_attn_weights, is_causal=is_causal)
        if self.batch_first:
            batch, target_len, _ = query.shape
            source_len = key.shape[1]
        else:
            target_len, batch, _ = query.shape
            source_len = key.shape[0]
            query, key, value = query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1)
        def project(layer, x, length):
            return layer(x).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        q, k, v = project(self.q_proj, query, target_len), project(self.k_proj, key, source_len), project(self.v_proj, value, source_len)
        mask = attn_mask
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)
            elif mask.dim() == 3:
                if mask.shape[0] == batch:
                    mask = mask.unsqueeze(1)
                elif mask.shape[0] == batch * self.num_heads:
                    mask = mask.reshape(batch, self.num_heads, target_len, source_len)
                else:
                    mask = mask.unsqueeze(1)
            if mask.dtype == torch.bool:
                mask = ~mask
            else:
                mask = mask.to(dtype=q.dtype)
        if key_padding_mask is not None:
            # Original accepts bool masks, True means blocked.
            if key_padding_mask.dtype != torch.bool:
                raise TypeError('Expected boolean key_padding_mask')
            allowed = ~key_padding_mask.unsqueeze(1).unsqueeze(2)
            if mask is None:
                mask = allowed
            elif mask.dtype == torch.bool:
                mask = mask & allowed
            else:
                mask = mask.masked_fill(~allowed, float('-inf'))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                             dropout_p=self.dropout if self.training else 0.0,
                                             is_causal=False)
        out = out.transpose(1, 2).contiguous().view(batch, target_len, self.embed_dim)
        out = self.out_proj(out)
        if not self.batch_first:
            out = out.transpose(0, 1)
        return out, None

    MultiheadAttentionLoRA.forward = forward
    return original
