# 5. Aplicație: filtrare prin proiecție

$y \in \mathbb{R}^N$, semnal discret modelat ca $y = s + \epsilon$, $s$ componenta utilă, $\epsilon$ zgomot.
Alegem $W \subset \mathbb{R}^N$ s.s.l. relevant pentru comportamentul asteptat a $s$.

Fie: $\hat{s}=\operatorname{proj}_W(y)=\arg\min_{w\in W}\|y-w\|^2 \Rightarrow \left\{\begin{aligned}
y &= \hat{s}+r,\\
r &= y-\hat{s}\in W^\perp \Rightarrow \left\{\begin{aligned}
&\hat{s}\ \text{cea mai bună aproximare a lui } y \text{ în } W,\\
&r\ \text{reziduu (componenta nepotrivită cu modelul ales)}
\end{aligned}\right.\\
\|y\|^2 &= \|\hat{s}\|^2+\|r\|^2
\end{aligned}\right.$
