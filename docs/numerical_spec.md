# TinyStories-3M integer transformer block

One block consumes 32 token vectors and produces 32 updated vectors. Each token has 128 features. The same seven steps run in blocks 0–7 with different learned parameters. The host prepares the embeddings before block 0 and handles the final normalization and vocabulary projection after block 7.

Read the first equation in each part as the model computation. The steps underneath describe how [the C block](../src/sw/blocks/block0.c) represents it with integers. The [exporter](../src/python/tinystories_integer/parameters.py) prepares the constants offline. The bare-metal code never reconstructs floating-point tensors.

## Follow one block

The batch dimension is always one and is omitted below. Rows are tokens and columns are features. A weight matrix has one row per output feature. The same weights and biases apply to every token in a block.

| Part | Inputs | Result | Stored shape | Format |
|---|---|---|---|---|
| [1. LayerNorm 1](#part-1-layernorm-1) | Block input X | L₁ | 32 × 128 | INT8 |
| [2. Q, K and V](#part-2-query-key-and-value) | L₁ | Q, K, V | 32 × 128 each | INT8 |
| [3. Attention](#part-3-causal-self-attention) | Q, K, V | Concatenated context C | 32 × 128 | INT8 |
| [4. First residual](#part-4-output-projection-and-first-residual) | C and original X | R | 32 × 128 | INT32 |
| [5. LayerNorm 2](#part-5-layernorm-2) | R | L₂ | 32 × 128 | INT8 |
| [6. Expansion and GELU](#part-6-mlp-expansion-and-gelu) | L₂ | G | 32 × 512 | INT8 |
| [7. Second residual](#part-7-mlp-output-and-second-residual) | G and saved R | Y, then next block input | 32 × 128 | INT32, then INT8 |

**Keep two values for later.** Part 1 reads X, but Part 4 still needs the original X. Part 5 reads R, but Part 7 still needs the original R. The two skip connections carry the unnormalized values.

## Notation and rounding

Use $t$ for the current token, $j$ for a key token, $k$ for an input feature and $o$ for an output feature. The hidden width is $D=128$. Head $h$ contains $d=8$ features, with $0\le h<16$. The block index $b$ is implicit except at block boundaries.

For tensor $X$, the stored integer is $q_X$, its scale is $s_X$ and its zero point is $z_X$. Write $c_X=q_X-z_X$ for the centered integer. The represented value is $s_X c_X$. Subtracting a zero point changes the integer origin without changing the scale.

### Quantization before inference

The host encodes the first block input using the [verified profile](../models/profiles/int8_boundaries_v1.json). Here $\mathrm{sat}_8$ clamps to the signed range from −128 to 127 and $\mathrm{even}$ rounds to nearest with ties to even.

```math
q_X=\mathrm{sat}_8\left(\mathrm{even}(X/s_X)+z_X\right)
```

For example, at scale $2^{-8}$ and zero point 0, the value 0.25 becomes code 64. The INT8 projection weights already come from the TFLite files. The exporter also encodes constants for operations such as normalization and softmax.

### Requantization during inference

An accumulator $a$ represents a value at scale $s_a$. To store that value at scale $s_B$, the exporter approximates the ratio with an integer multiplier $M$ and a right shift $r$. The ordinary single-round conversion is

```math
M=\mathrm{even}\left(2^r\frac{s_a}{s_B}\right),\qquad
\rho_r(p)=\left\lfloor\frac{p+2^{r-1}}{2^r}\right\rfloor
```

```math
q_B=\mathrm{sat}_8\left(\rho_r(aM)+z_B\right)
```

The runtime shift rounds to nearest with ties toward positive infinity. For example, −1.5 rounds to −1. For INT32 outputs, omit the INT8 clamp and require the result to fit. The final GELU product has a separate two-round rule in Part 6.

| XRequant mode | Input → output | Operation |
|---|---|---|
| 0 | INT64 → INT32 | Rounded shift only |
| 1 | INT64 → INT8 | Multiply, round, add output zero point and clamp |
| 2 | INT32 → INT8 | Same conversion with an INT32 input |
| 3 | INT8 → INT32 | Subtract input zero point, multiply and round |
| 4 | INT32 → INT8 | Q31 multiplication, second rounding, output zero point and clamp |

The [scalar routines](../src/sw/backends/scalar/requantization.c) and [register routines](../src/sw/requantization.c) implement the same conversions. Modes 2 and 4 process pairs when possible. XTile computes matrix products. C handles bias, reductions, lookups and residual additions. See [XTile](xtile.md) and [XRequant](xrequant_register_v1.md) for the hardware interfaces.

The tables below show the accelerated implementation in execution order. CPU denotes ordinary integer instructions. XTile performs the centered matrix products, and XRequant performs the indicated conversions. The exporter supplies the multipliers, zero points and lookup tables. Each table uses local names for intermediate values. $\mathrm{isqrt}(x)$ returns $\lfloor\sqrt{x}\rfloor$.

## Part 1. LayerNorm 1

```math
\mu_t=\frac{1}{D}\sum_k X_{tk},\qquad
v_t=\frac{1}{D}\sum_k (X_{tk}-\mu_t)^2
```

```math
L_{1,tk}=\gamma_{1,k}\frac{X_{tk}-\mu_t}{\sqrt{v_t+\epsilon}}+\beta_{1,k}
```

Each token has its own mean and variance over 128 features. The learned gain and offset depend on the feature. The [LayerNorm kernels](../src/sw/layernorm.c) use the same integer algorithm for both normalizations.

### Integer implementation

Let the input scale be $2^{-F}$ with zero point 0. For a single token, omit $t$. The integer row sum $m$ represents the mean at scale $2^{-(F+7)}$ because $D=2^7$. Multiplying each code by 128 before subtraction avoids rounding the mean.

| Operation | Integer equation | Execution |
|---|---|---|
| Row sum | $`m=\sum_k q_{X,k}`$ | CPU |
| Center each feature | $`\delta_k=128q_{X,k}-m`$ | CPU |
| Square in INT64 | $`p_k=\delta_k^2`$ | CPU |
| Round each square | $`u_k=\rho_{F+7}(p_k)`$ | XRequant mode 0 |
| Accumulate variance | $`v_q=\sum_k u_k`$ | CPU |
| Inverse standard deviation | $`I=\mathrm{isqrt}(\lfloor 2^{F+46}/(v_q+\epsilon_q)\rfloor)`$ | CPU |
| Multiply in INT64 | $`w_k=\delta_k I`$ | CPU |
| Normalize to scale $`2^{-16}`$ | $`n_k=\rho_{F+7}(w_k)`$ | XRequant mode 0 |
| Apply gain and offset | $`a_k=n_k q_{\gamma_1,k}+2^{16}q_{\beta_1,k}`$ | CPU |
| Convert to INT8 | $`q_{L_1,k}=\mathrm{sat}_8(\rho_{47}(a_k M_{L_1})+z_{L_1})`$ | XRequant mode 1 |

```math
m=\sum_k q_{X,k},\qquad \delta_k=Dq_{X,k}-m
```

**First conversion.** Square each difference in INT64, then round each square into INT32 with mode 0. Sum those rounded values to form the variance code $v_q$. The extra factor of 128 in the sum is absorbed into the variance scale $2^{-(F+14)}$.

```math
u_k=\rho_{F+7}(\delta_k^2),\qquad v_q=\sum_k u_k
```

Add the encoded epsilon before division. The integer square root returns the floor. The resulting inverse standard deviation $I$ has scale $2^{-16}$.

```math
\epsilon_q=\mathrm{even}(\epsilon\,2^{F+14}),\qquad
I=\left\lfloor\sqrt{\left\lfloor\frac{2^{F+46}}{v_q+\epsilon_q}\right\rfloor}\right\rfloor
```

**Second conversion.** Multiply the centered difference by $I$ in INT64. Mode 0 rounds the normalized value to scale $2^{-16}$. The exporter encodes both gain and offset at that same scale. Align the offset to the product scale before adding it.

```math
n_k=\rho_{F+7}(\delta_k I),\qquad
a_k=n_k q_{\gamma_1,k}+2^{16}q_{\beta_1,k}
```

**Third conversion.** Mode 1 converts the INT64 affine output at scale $2^{-32}$ to the INT8 format consumed by all three projections.

```math
q_{L_1,k}=\mathrm{sat}_8\left(\rho_{47}(a_k M_{L_1})+z_{L_1}\right)
```

| Blocks | Input fraction bits F | Both mode 0 shifts | Variance scale | Encoded epsilon | Inverse numerator |
|---|---:|---:|---|---:|---|
| 0 and 2–7 | 8 | 15 | `2^-22` | 42 | `2^54` |
| 1 | 7 | 14 | `2^-21` | 21 | `2^53` |

## Part 2. Query, key and value

```math
Q=L_1W_Q^\top,\qquad K=L_1W_K^\top,\qquad V=L_1W_V^\top
```

Each projection uses its own 128 × 128 matrix. These three projections have no bias. They share the same input but produce three different INT8 tensors, each with its own output scale and zero point.

### Integer implementation

For each projection $B\in\{Q,K,V\}$, [the projection kernel](../src/sw/projection.c) computes the centered dot product in INT32. Weight zero points are zero. The accumulator scale is $s_{L_1}s_{W_B}$.

| Operation | Integer equation | Execution |
|---|---|---|
| Center activations | $`c_{L_1,tk}=q_{L_1,tk}-z_{L_1}`$ | XTile |
| Accumulate in INT32 | $`A_{B,to}=\sum_{k=0}^{127}c_{L_1,tk}q_{W_B,ok}`$ | XTile |
| Convert to INT8 | $`q_{B,to}=\mathrm{sat}_8(\rho_{39}(A_{B,to}M_B)+z_B)`$ | XRequant mode 2 |
| Select head $`h`$ | $`q_{B_h,t\ell}=q_B[t,8h+\ell]`$ | CPU indexing |

```math
A_{B,to}=\sum_{k=0}^{127} c_{L_1,tk}\,q_{W_B,ok}
```

**Requantize each projection separately.** Mode 2 converts the entire accumulator before the next projection reuses that storage.

```math
M_B=\mathrm{even}\left(2^{39}\frac{s_{L_1}s_{W_B}}{s_B}\right),\qquad
q_{B,to}=\mathrm{sat}_8\left(\rho_{39}(A_{B,to}M_B)+z_B\right)
```

For token $t$, head $h$ uses columns $8h$ through $8h+7$ in each matrix. For example, head 1 reads features 8–15 of every token. Splitting the columns into heads changes indexing only.

## Part 3. Causal self-attention

```math
S_h=Q_hK_h^\top,\qquad P_h=\mathrm{softmax}_{\mathrm{causal}}(S_h),\qquad C_h=P_hV_h
```

```math
C=\mathrm{concat}(C_0,\ldots,C_{15})
```

Each head maps 32 × 8 queries and keys to 32 × 32 scores. The score scale in this model is $s_Qs_K$. There is no extra division by $\sqrt{8}$ in this computation. Row $t$ may attend only to keys $0$ through $t$.

### Integer implementation

The table follows one head. For $j>t$, set $E_{tj}=0$ without evaluating the distance or the lookup. For allowed keys, skip interpolation and set $E_{tj}=0$ when $u\ge 16\cdot 2^{16}$. The CPU gathers Q and K by head and transposes each head of V for the second XTile product.

| Operation | Integer equation | Execution |
|---|---|---|
| Compute INT32 scores | $`A_{tj}=\sum_{\ell=0}^{7}c_{Q,t\ell}c_{K,j\ell}`$ | XTile |
| Distance from the allowed maximum | $`\Delta_{tj}=\max_{0\le i\le t} A_{ti}-A_{tj}`$ | CPU |
| Scale the distance | $`u=\rho_{24}(\Delta_{tj}M_s)`$ | CPU |
| Split the lookup coordinate | $`i=\lfloor u/256\rfloor,\quad f=u-256i`$ | CPU |
| Interpolate the exponential | $`E_{tj}=L_i+\rho_8((L_{i+1}-L_i)f)`$ | CPU |
| Sum the row in INT64 | $`Z_t=\sum_{j=0}^{t}E_{tj}`$ | CPU |
| Quantize probabilities | $`q_{P,tj}=\lfloor(2^{16}E_{tj}+\lfloor Z_t/2\rfloor)/Z_t\rfloor`$ | CPU |
| Accumulate context in INT64 | $`A_{C,t\ell}=\sum_{j=0}^{31}q_{P,tj}c_{V,j\ell}`$ | XTile |
| Place each head in INT32 storage | $`A_C[t,8h+\ell]=A_{C,t\ell}`$ | CPU |
| Convert context to INT8 | $`q_C=\mathrm{sat}_8(\rho_{46}(A_CM_C)+z_C)`$ | XRequant mode 2 |

### Scores and causal mask

For one head, let $\ell$ index its eight features. [The attention kernel](../src/sw/attention.c) computes INT32 scores, then subtracts the largest allowed score in each row. The nonnegative distance below uses the opposite sign of the stored shifted score.

```math
A_{tj}=\sum_{\ell=0}^{7}c_{Q,t\ell}c_{K,j\ell},\qquad
\Delta_{tj}=\max_{0\le i\le t}A_{ti}-A_{tj}\quad(j\le t)
```

For token 1, only keys 0 and 1 participate in the maximum and denominator. The exponential kernel writes zero for every later key. A masked entry therefore contributes no probability even though its temporary storage contains zero.

### Integer softmax

**Convert the score distance to a lookup coordinate.** C computes an INT64 product and rounds to 16 fractional bits. This conversion runs in software.

```math
M_s=\mathrm{even}(s_Qs_K\,2^{40}),\qquad u=\rho_{24}(\Delta_{tj}M_s)
```

The 4,097-entry table stores $L_i=\mathrm{even}(2^{30}e^{-i/256})$ for indices 0 through 4,096. For $u\ge16\cdot2^{16}$ the exponential is zero. Otherwise use the upper bits for the table index and the lower eight bits for interpolation.

```math
i=\lfloor u/256\rfloor,\qquad f=u-256i,\qquad
E_{tj}=L_i+\rho_8((L_{i+1}-L_i)f)
```

**Quantize the probabilities.** Sum the allowed exponentials in INT64. Each probability is rounded independently into INT32 at scale $2^{-16}$. The stored code for one is 65,536. An entire row can differ slightly from that sum.

```math
Z_t=\sum_{j=0}^{t} E_{tj},\qquad
q_{P,tj}=\left\lfloor\frac{2^{16}E_{tj}+\lfloor Z_t/2\rfloor}{Z_t}\right\rfloor
```

### Context and head concatenation

```math
A_{C,t\ell}=\sum_{j=0}^{31}q_{P,tj}c_{V,j\ell},\qquad
s_{A_C}=2^{-16}s_V
```

The accelerated backend uses XTile for both matrix products. For the second product, INT32 probabilities multiply INT8 values. XTile writes INT64 results, which must fit INT32 when C places each head back into columns $8h$ through $8h+7$. This cast preserves the scale.

**Requantize the concatenated context.** Mode 2 converts the 32 × 128 INT32 tensor to the INT8 input of Part 4.

```math
M_C=\mathrm{even}\left(2^{46}\frac{2^{-16}s_V}{s_C}\right),\qquad
q_C=\mathrm{sat}_8\left(\rho_{46}(A_CM_C)+z_C\right)
```

## Part 4. Output projection and first residual

```math
O=CW_O^\top+b_O,\qquad R=X+O
```

The output projection mixes the 16 heads using a 128 × 128 matrix. The skip connection comes from X before LayerNorm 1. Both branches must represent the same unit before addition.

### Integer implementation

| Operation | Integer equation | Execution |
|---|---|---|
| Project the context | $`p_{to}=\sum_{k=0}^{127}c_{C,tk}q_{W_O,ok}`$ | XTile |
| Add bias | $`A_{O,to}=p_{to}+q_{b_O,o}`$ | CPU |
| Convert to INT8 | $`q_O=\mathrm{sat}_8(\rho_{39}(A_OM_O)+z_O)`$ | XRequant mode 2 |
| Align the projection to $`2^{-16}`$ | $`d_O=\rho_{22}((q_O-z_O)M_{O,R})`$ | XRequant mode 3 |
| Align the skip and store the INT32 sum | $`q_R=2^{16-F}q_X+d_O`$ | CPU |

XTile computes the dot product, then C adds the INT32 bias once per output feature. The bias has the accumulator scale $s_Cs_{W_O}$.

```math
A_{O,to}=\sum_{k=0}^{127}c_{C,tk}q_{W_O,ok}+q_{b_O,o}
```

**First conversion.** Mode 2 preserves the projection’s INT8 output, including its rounding and saturation. As in Part 2, the multiplier uses the accumulator scale divided by the destination scale.

```math
q_O=\mathrm{sat}_8\left(\rho_{39}(A_OM_O)+z_O\right)
```

**Second conversion.** Mode 3 centers this INT8 output and converts it to INT32 at scale $2^{-16}$. The original input reaches that scale by exact multiplication. The [residual kernel](../src/sw/residual.c) adds the two branches without further rounding.

```math
M_{O,R}=\mathrm{even}(s_O\,2^{16+22}),\qquad
q_R=2^{16-F}q_X+\rho_{22}(c_OM_{O,R})
```

The input multiplier is 512 for block 1 and 256 elsewhere. Keep $q_R$ in INT32 for both Part 5 and Part 7. Bypassing the intermediate INT8 projection would remove a rounding and clipping point.

## Part 5. LayerNorm 2

```math
\mu'_t=\frac{1}{D}\sum_k R_{tk},\qquad
v'_t=\frac{1}{D}\sum_k(R_{tk}-\mu'_t)^2
```

```math
L_{2,tk}=\gamma_{2,k}\frac{R_{tk}-\mu'_t}{\sqrt{v'_t+\epsilon}}+\beta_{2,k}
```

LayerNorm 2 has independent gain and offset parameters. Its input is the INT32 residual R at scale $2^{-16}$ for every block. This fixes $F=16$ in the Part 1 algorithm.

### Integer implementation

The feature sum now represents the mean at scale $2^{-23}$. Mode 0 converts squared differences from scale $2^{-46}$ to $2^{-23}$. Summing the 128 terms gives the variance code at scale $2^{-30}$.

| Operation | Integer equation | Execution |
|---|---|---|
| Row sum | $`m=\sum_k q_{R,k}`$ | CPU |
| Center each feature | $`\delta_k=128q_{R,k}-m`$ | CPU |
| Square in INT64 | $`p_k=\delta_k^2`$ | CPU |
| Round each square | $`u_k=\rho_{23}(p_k)`$ | XRequant mode 0 |
| Accumulate variance | $`v_q=\sum_k u_k`$ | CPU |
| Inverse standard deviation | $`I=\mathrm{isqrt}(\lfloor 2^{62}/(v_q+10737)\rfloor)`$ | CPU |
| Multiply in INT64 | $`w_k=\delta_k I`$ | CPU |
| Normalize to scale $`2^{-16}`$ | $`n_k=\rho_{23}(w_k)`$ | XRequant mode 0 |
| Apply gain and offset | $`a_k=n_k q_{\gamma_2,k}+2^{16}q_{\beta_2,k}`$ | CPU |
| Convert to INT8 | $`q_{L_2,k}=\mathrm{sat}_8(\rho_{47}(a_k M_{L_2})+z_{L_2})`$ | XRequant mode 1 |

```math
\delta_k=128q_{R,k}-\sum_i q_{R,i},\qquad
v_q=\sum_k\rho_{23}(\delta_k^2)
```

```math
I=\left\lfloor\sqrt{\left\lfloor\frac{2^{62}}{v_q+10737}\right\rfloor}\right\rfloor,\qquad
n_k=\rho_{23}(\delta_k I)
```

The second mode 0 shift gives the normalized code at scale $2^{-16}$. Apply the learned affine transform in INT64. Mode 1 then converts the result to the INT8 input of the MLP.

```math
a_k=n_kq_{\gamma_2,k}+2^{16}q_{\beta_2,k},\qquad
q_{L_2,k}=\mathrm{sat}_8\left(\rho_{47}(a_kM_{L_2})+z_{L_2}\right)
```

## Part 6. MLP expansion and GELU

```math
U=L_2W_1^\top+b_1,\qquad G=\mathrm{GELU}(U)
```

```math
\mathrm{GELU}(u)\approx\frac{u}{2}\left[1+\tanh\left(\sqrt{\frac{2}{\pi}}(u+0.044715u^3)\right)\right]
```

The first MLP matrix has shape 512 × 128. It expands each token to 512 features. GELU operates independently on all 16,384 entries. The subscripts 1 and 2 on MLP weights identify the expansion and output layers. Every token uses the same matrix within a layer.

### Integer implementation

The constants $c_{1/2}$, $c_{\alpha}$ and $c_{\lambda}$ are the centered integer codes for $0.5$, $\alpha=0.044715$ and $\lambda=\sqrt{2/\pi}$. A numeric subscript such as $q_{94}$ identifies the tensor in the exported graph. T92 and T94 both read T89. The last two rows describe one mode 4 conversion.

| Operation | Integer equation | Execution |
|---|---|---|
| Expansion dot product | $`p_{to}=\sum_{k=0}^{127}c_{L_2,tk}q_{W_1,ok}`$ | XTile |
| Add bias | $`A_{U,to}=p_{to}+q_{b_1,o}`$ | CPU |
| T89 · Expansion | $`q_U=\mathrm{sat}_8(\rho_{39}(A_UM_U)+z_U)`$ | XRequant mode 2 |
| T92 · Half input | $`q_H=\mathrm{sat}_8(\rho_{38}(c_U c_{1/2} M_H)+z_H)`$ | CPU product → XRequant mode 2 |
| T94 · Cube | $`q_{94}=\mathrm{sat}_8(\rho_{45}(c_U^3 M_{94})+z_{94})`$ | CPU cube → XRequant mode 2 |
| T96 · Weighted cube | $`q_J=\mathrm{sat}_8(\rho_{38}(c_{94}c_{\alpha}M_J)+z_J)`$ | CPU product → XRequant mode 2 |
| Align both branches in INT64 | $`w=c_UM_{U,S}+c_JM_{J,S}`$ | CPU |
| T97 · Round the sum | $`q_S=\mathrm{sat}_8(\rho_{31}(w)+z_S)`$ | XRequant mode 1 with multiplier 1 |
| T99 · Tanh argument | $`q_T=\mathrm{sat}_8(\rho_{38}(c_S c_{\lambda}M_T)+z_T)`$ | CPU product → XRequant mode 2 |
| T101 · Tanh lookup | $`q_{101}=L_{q_T+128}`$ | CPU |
| T102 · Add one at scale $`2^{-24}`$ | $`q_{102}=q_{101}+2^{24}`$ | CPU |
| T103 · Convert the factor | $`q_B=\mathrm{sat}_8(\rho_{47}(q_{102}M_B)+z_B)`$ | XRequant mode 2 |
| Multiply the centered branches | $`p=c_H c_B`$ | CPU |
| T104 · First rounding | $`a=\rho_{31}(pM_{31})`$ | XRequant mode 4 |
| T104 · Second rounding and clamp | $`q_G=\mathrm{sat}_8(\mathrm{away}(a/2^r)+z_G)`$ | Same mode 4 instruction |

### Expansion

```math
A_{U,to}=\sum_{k=0}^{127}c_{L_2,tk}q_{W_1,ok}+q_{b_1,o},\qquad
q_U=\mathrm{sat}_8\left(\rho_{39}(A_UM_U)+z_U\right)
```

Mode 2 produces the INT8 expansion tensor. Both GELU branches start from this rounded tensor. One branch retains half the input while the other computes the factor involving tanh.

### GELU intermediates

The [GELU kernels](../src/sw/gelu.c) use the exported integer coefficients for one half, the cubic coefficient and the tanh argument coefficient. Each INT8 intermediate has its own scale and zero point.

**Round the branch sum once.** For T97, let $S$ denote the sum. The two multipliers approximate $2^{31}s_U/s_S$ and $2^{31}s_J/s_S$. The separate products stay wide until after addition.

```math
q_S=\mathrm{sat}_8\left(\rho_{31}(c_UM_{U,S}+c_JM_{J,S})+z_S\right)
```

**Look up tanh.** For argument tensor $T$ at T99, the exporter prepares a table for every possible signed INT8 code $i$.

```math
L_{i+128}=\mathrm{even}\left(2^{24}\tanh((i-z_T)s_T)\right)
```

**Round the final product twice.** The exporter decomposes $s_Hs_B/s_G$ into a Q31 multiplier and a second shift $r$. It rounds the positive normalized fraction to the nearest Q31 integer with ties up and renormalizes if the result reaches $2^{31}$.

```math
p=c_Hc_B,\qquad a=\rho_{31}(pM_{31}),\qquad
q_G=\mathrm{sat}_8\left(\mathrm{away}(a/2^r)+z_G\right)
```

The first step rounds ties toward positive infinity. The second rounds to nearest with ties away from zero, so −1.5 becomes −2. When the second shift is zero, the second step leaves $a$ unchanged. A single combined shift can produce a different output code.

## Part 7. MLP output and second residual

```math
B_2=GW_2^\top+b_2,\qquad Y=R+B_2
```

The second MLP matrix has shape 128 × 512. It returns the feature width to 128 so the output can be added to the residual saved in Part 4.

### Integer implementation

| Operation | Integer equation | Execution |
|---|---|---|
| Project back to 128 features | $`p_{to}=\sum_{k=0}^{511}c_{G,tk}q_{W_2,ok}`$ | XTile |
| Add bias | $`A_{B_2,to}=p_{to}+q_{b_2,o}`$ | CPU |
| Convert to INT8 | $`q_{B_2}=\mathrm{sat}_8(\rho_{39}(A_{B_2}M_{B_2})+z_{B_2})`$ | XRequant mode 2 |
| Align the projection to $`2^{-16}`$ | $`d_{B_2}=\rho_{22}((q_{B_2}-z_{B_2})M_{B_2,Y})`$ | XRequant mode 3 |
| Add the saved residual and store INT32 | $`q_Y=q_R+d_{B_2}`$ | CPU |
| Convert the block output to INT8 | $`q_{\mathrm{out}}=\mathrm{sat}_8(\rho_{16-F_{\mathrm{out}}}(q_Y))`$ | XRequant mode 2 with multiplier 1 |

**Projection.** Compute the 512-term dot product, add the bias and preserve the INT8 projection using mode 2.

```math
A_{B_2,to}=\sum_{k=0}^{511}c_{G,tk}q_{W_2,ok}+q_{b_2,o}
```

```math
q_{B_2}=\mathrm{sat}_8\left(\rho_{39}(A_{B_2}M_{B_2})+z_{B_2}\right)
```

**Residual.** Mode 3 converts the centered projection to scale $2^{-16}$. The saved residual already uses that scale. Their sum is the INT32 result checked before the block boundary.

```math
M_{B_2,Y}=\mathrm{even}(s_{B_2}2^{16+22}),\qquad
q_Y=q_R+\rho_{22}(c_{B_2}M_{B_2,Y})
```

**Block boundary.** Mode 2 uses multiplier 1 and zero point 0. The next block consumes these INT8 codes directly.

```math
q_{\mathrm{out}}=\mathrm{sat}_8\left(\rho_{16-F_{\mathrm{out}}}(q_Y)\right)
```

| Block | Input scale | Output scale | Final right shift |
|---|---|---|---:|
| 0 | `2^-8` | `2^-7` | 9 |
| 1 | `2^-7` | `2^-8` | 8 |
| 2–6 | `2^-8` | `2^-8` | 8 |
| 7 | `2^-8` | `2^-7` | 9 |

## Worked example from block 0

These are stored integer codes from a native scalar C run on fixture 0 (`benchmark`), token 0, feature 0. Each dot product still uses the full input row. At the MLP expansion, the table follows the first of 512 features. A code has meaning only together with its tensor’s scale and zero point.

| Part | Observed values | How to read them |
|---|---|---|
| 1 | X = −22, L₁ = −38 | L₁ has zero point −17, so its first centered code is −21. |
| 2 | Q accumulator = −658, Q = −14, K = −37, V = 14 | The Q multiplier is 1,280,944,693. Shift 39 rounds the product to −2, then the Q zero point −12 gives −14. |
| 3 | First probability = 65,536, context accumulator = 655,360, C = 19 | Token 0 sees only itself. Its centered V is 14 − 4 = 10, so the accumulator is 65,536 × 10. |
| 4 | O = −10, R = −4,960 | The aligned skip is −22 × 256 = −5,632. The projection contributes 672. |
| 5 | L₂ = −14 | Its zero point is 2, giving −16 for the first centered MLP input. |
| 6 | U = 74, G = −24 | The corresponding zero points are 37 and −88. The two centered values are 37 and 64. |
| 7 | B₂ = 86, aligned branch = 13,048, Y = 8,088 | Adding −4,960 gives 8,088. Rounding by 512 gives code 16, matching the fixture and becoming block 1’s first input code. |

## What the checks establish

The [full-chain test](../tests/sw/full/README.md) compares both the wide INT32 sum and the final INT8 output at each block boundary. The native scalar run matched 262,144 values of each type across eight inputs and 64 block checks. These are exact comparisons against the frozen integer reference.

A comparison with the mixed-precision TFLite graph asks a different question. A local check starts from reference inputs to isolate one operation. A chained check carries earlier rounding differences forward. The table summarizes the original eight-case comparisons within each block. Agreement means an exact match of integer codes. Relative L2 compares the norm of the error with the norm of the reference.

| Part | Local input from the reference | Chained input from earlier parts |
|---|---|---|
| 1 | At most one code difference | Starts from the same block input |
| 2 | 786,432 projection codes matched | 98.083%–99.756% agreement |
| 3 | 99.927%–100% agreement after context conversion | Context relative L2 of 0.169%–1.403% |
| 4 | 262,144 projection codes matched | Residual relative L2 of 0.372%–1.446% |
| 5 | 99.658%–99.927% agreement | 83.698%–97.607% agreement |
| 6 | 1,048,576 expansion codes matched, with exact local GELU outputs | 76.581%–95.123% GELU agreement |
| 7 | 99.683%–99.937% boundary agreement | 77.808%–95.776% boundary agreement, at most five codes difference |

These are within-block comparisons with TFLite. They do not measure language-model accuracy.

The [validation records](../results/validation/) and [export guide](tflite_c_export.md) describe the inputs and checks. The kernels assume intermediate products and rounding offsets fit INT64 and that values stored as INT32 are in range. Recheck those bounds when changing the model.

