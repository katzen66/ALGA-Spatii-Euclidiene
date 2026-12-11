# 3. Formula proiecției pe subspații

Pentru $W$ cu baza ortonormată $\{e_1,\ldots,e_k\}$:
$$
\operatorname{proj}_W(v)=\sum_{i=1}^{k}\langle v,e_i\rangle\, e_i
\qquad
\left(\text{în general: } \sum_{i=1}^{k}\frac{\langle v,e_i\rangle}{\langle e_i,e_i\rangle}e_i\right)
$$

**Derivare:** cu $p=\sum c_i e_i$ și condiția $v-p\perp W$, din $\langle v-p,e_j\rangle=0$ rezultă $c_j=\langle v,e_j\rangle$.

**Verificare:** $v=\operatorname{proj}_W(v)+\bigl(v-\operatorname{proj}_W(v)\bigr)$, cu $v-\operatorname{proj}_W(v)\in W^\perp$.
