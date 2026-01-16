import torch.nn as nn
from torch.nn import functional as F
import torch

DROPOUT_RATE = 0.1

# a causal transformer block
# 因果注意力块 (Causal_Transformer_Block) - 单层处理器
# 作用：完成一层的转化和理解
# 输入 x
#   ↓
# 层归一化（标准化数据）
#   ↓
# 多头自注意力（互相关注）+ 残差连接（保留原信息）
#   ↓
# 层归一化
#   ↓
# 前向网络（升维→激活→降维）+ 残差连接
#   ↓
# 输出 x
# 完整数据流
# 训练时：
#   动作序列 → forward() → 预测 logits → 与真实动作对比 → 计算损失 → 更新参数

# 推理时（自动生成）：
#   开始符号 → 逐步生成 → 机器人执行 → 获得奖励
# 为什么要使用因果注意力？
# 动作是序列数据（有时序关系），每个动作只能看到过去，不能看到未来，因果掩码确保了这个约束
# 就像写故事一样，第 3 章只能基于第 1、2 章，不能看第 4 章！
class Causal_Transformer_Block(nn.Module):
    def __init__(self, seq_len, latent_dim, num_head) -> None:
        super().__init__()
        self.num_head = num_head
        self.latent_dim = latent_dim
        self.ln_1 = nn.LayerNorm(latent_dim)
        self.attn = nn.MultiheadAttention(latent_dim, num_head, dropout=DROPOUT_RATE, batch_first=True)
        self.ln_2 = nn.LayerNorm(latent_dim)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, 4 * latent_dim),
            nn.GELU(),
            nn.Linear(4 * latent_dim, latent_dim),
            nn.Dropout(DROPOUT_RATE),
        )

        # self.register_buffer("attn_mask", torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool())
    
    def forward(self, x):
        attn_mask = torch.triu(torch.ones(x.shape[1], x.shape[1], device=x.device, dtype=torch.bool), diagonal=1)
        x = self.ln_1(x)
        x = x + self.attn(x, x, x, attn_mask=attn_mask)[0]
        x = self.ln_2(x)
        x = x + self.mlp(x)
        
        return x

# use self-attention instead of RNN to model the latent space sequence
# 潜在空间 Transformer 模型 (Latent_Model_Transformer) - 总指挥
# 作用：整合所有层，形成完整的序列生成模型
# 输入动作特征 (batch_size, seq_len, input_dim)
#     ↓
# 线性投影 → 升维到潜在空间 (latent_dim=256)
#     ↓
# 加位置编码 → 告诉模型每个时刻的位置信息
#     ↓
# 经过 3 层因果 Transformer 块处理
#     ↓
# 线性输出层 → 投影到动作维度 (output_dim)
#     ↓
# 输出 logits（原始分数）
class Latent_Model_Transformer(nn.Module):
    def __init__(self, input_dim, output_dim, seq_len, latent_dim=256, num_head=8, num_layer=3) -> None:
        super().__init__()
        # input_dim：输入动作特征的维度（如：7 维机械臂动作）
        self.input_dim = input_dim
        # output_dim：输出动作的维度（预测的可能性）
        self.output_dim = output_dim
        # seq_len：序列长度（比如预测 16 步未来动作）
        self.seq_len = seq_len
        # latent_dim=256：中间处理空间维度（越大越能捕捉复杂信息）
        self.latent_dim = latent_dim
        # num_head=8：多头注意力的头数
        self.num_head = num_head
        # num_layer=3：堆叠 3 层 Transformer 块
        self.num_layer = num_layer
        self.input_layer = nn.Linear(input_dim, latent_dim)
        self.weight_pos_embed = nn.Embedding(seq_len, latent_dim)
        self.attention_blocks = nn.Sequential(
            nn.Dropout(DROPOUT_RATE),
            *[Causal_Transformer_Block(seq_len, latent_dim, num_head) for _ in range(num_layer)],
            nn.LayerNorm(latent_dim)
        )
        self.output_layer = nn.Linear(latent_dim, output_dim)
    
    def forward(self, x):
        x = self.input_layer(x)
        x = x + self.weight_pos_embed(torch.arange(x.shape[1], device=x.device))
        x = self.attention_blocks(x)
        logits = self.output_layer(x)

        return logits
    
    @torch.no_grad()
    def generate(self, n, temperature=0.1, x=None):
        if x is None:
            x = torch.zeros((n, 1, self.input_dim), device=self.weight_pos_embed.weight.device)
        for i in range(self.seq_len):
            logits = self.forward(x)[:, -1]
            probs = torch.softmax(logits / temperature, dim=-1)
            samples = torch.multinomial(probs, num_samples=1)[..., 0]
            samples_one_hot = F.one_hot(samples.long(), num_classes=self.output_dim).float()
            x = torch.cat([x, samples_one_hot[:, None, :]], dim=1)
        
        return x[:, 1:, :]

