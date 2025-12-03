在 colab 中运行
![Siglip](/pic/Structure.png)

### Residual Connection 残差连接

深层网络越深，容易出现**梯度消失**或**梯度爆炸**，导致训练困难。

残差通路的基本想法是：

让网络学习残差而不是直接学习映射

公式化表示：

假设某层原本希望学习的映射是：

$$H(x)$$

引入残差通路后，让网络学习：

$$F(x) = H(x) - x$$

则原映射可以写作：

$$H(x) = F(x) + x$$

- U-Net：**跳跃连接**就是一种残差通路，把 encoder 特征直接送到 decoder
- Transformer：残差通路出现在每个 Transformer block 的**多头注意力**和**前馈层**上：

```
输入 x
├─► Multi-Head Attention ─► 输出 + x (残差)
├─► Feed Forward ─► 输出 + x (残差)
```

### 代码理解

`nn.Linear(in_features, out_features, bias=True)`

- 输入：形状 (batch_size, \*, in_features) 的张量
- 输出：形状 (batch_size, \*, out_features) 的张量

`softmax`把注意力分数变成概率分布，用来告诉模型“我关注哪个位置更多”。
Attention：都使用 `Q·K -> softmax -> ·V`

Loss 激活函数的选择：

- **softmax**：多类别概率分布（互斥，和为 1），归一化为和为 1，损失是`CrossEntropyLoss`，`InfoNCE = softmax + cross entropy`。Clip 使用 softmax，需要把图像和文本的嵌入全部比较一遍，带来的计算和存储消耗巨大。并且比较得到的结果是不对称的，I2dotT1 和 I1dotT2 不一致。![Clip](/pic/Clip.png)
- **Sigmoid**：单个类别概率（每个元素独立），不一定归一化，二分类损失是`BCEWithLogitsLoss`。SIGLIP 使用 sigmoid ，可以并行计算。![Siglip](/pic/Siglip.png)

![损失函数区别](/pic/ClipetSiglip.png)

`intermediate_size: int = 3072`  
相当于把每个 token 的 768 个特征映射到 3072 个“组合特征”，激活函数（GELU）做非线性变换 → 让这些组合特征更复杂，再降回 768 → 得到更丰富的特征表示，同时可以直接加回残差。
![数据维度变化](/pic/dataDM.png)

### QKV

• Q（Query）= 我想找什么特征
• K（Key）= 每个 token 提供的内容标签
• V（Value）= 每个 token 的真实内容信息
![Q，K，V如何计算](/pic/QKV.png)
