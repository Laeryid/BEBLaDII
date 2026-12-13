# Phase 1 Alt: Warm-Start JEPA / Platonic Alignment для System 1 + Decoder (Plan C)

**Статус:** Экспериментальная ветка  
**Дата:** Декабрь 2026  
**База:** `storage/components/encoder/weights.pt` (Phase 1 step_19500) + `storage/components/decoder/weights.pt` (Phase 2 step_25000)

---

## 1. Мотивация и гипотеза

Диагностика текущего пространства `GrassmannianEncoder` ([eval_jepa_platonic_alignment.py](../../scripts/eval_jepa_platonic_alignment.py)) выявила двойственную картину:
- **Геометрия здорова:** коллапса нет (`rk_eff = 5.98 / 8.0`, `eff_dim = 50.9 / 96`, `rand_sim = 0.133`).
- **Семантика слабая (квази-ортогональный словарь):** синонимы лежат почти ортогонально (`1A-RU R@1 = 5.0%`, `pos_sim = 0.131` vs `neg_sim = 0.106`), а в тесте «перефраз vs антоним с теми же словами» (`1B`) текущий энкодер проигрывает в 96% случаев (`win_rate = 4.0%`). Причина — Phase 1 обучалась на чистой реконструкции поверх сырых `embed_tokens` Mistral-Nemo.

**Гипотеза:**
1. Можно переобучить текущий `GrassmannianEncoder` **без изменения архитектуры** (warm-start из финализированной System 1) совместно с **декодером Фазы 2** (`GrassmannianDecoder` + `NoiseRadarHead`), добавив **один семантический лосс** строго на семантическое ядро `0:96` (**Relational Platonic Alignment** к центрированному мультиязычному учителю).
2. 8 осей в $\mathbb{R}^{96}$ позволят разделить роли: главные оси сформируют плотные смысловые кластеры (*собака / пёс / dog*), а минорные оси + `96:128` сохранят $\ge 98\text{–}99\%$ точность декодирования (контролируется Режимом Б — случайные четвёрки токенов).
3. Совместное дообучение сразу с декодером Фазы 2 учитывает $\mathcal{O}(8)$-канонизацию и шумоустойчивость (искажения `corrupt_latent_cells`), избавляя от отдельного прогона Фазы 2.

---

## 2. Математическая формулировка

### 2.1. Relational Platonic Alignment Loss (строго на `0:96`)
Внутри каждого батча берём $M$ смысловых окон (сегментов по $W$ непустых клеток, например $W = 4\text{–}8$ клеток = 16–32 токена):
1. Для каждого окна $i$ строим усреднённый оператор плотности семантического ядра:
   $$\bar{\rho}^{\text{sem}}_i = \frac{1}{|C_i|} \sum_{c \in C_i} V_{i,c,:96}^T V_{i,c,:96} \in \mathbb{R}^{96 \times 96}.$$
2. Вычисляем матрицу Грассмановых сходств студента:
   $$S^{\text{stud}}_{ij} = \frac{\text{Tr}(\bar{\rho}^{\text{sem}}_i \bar{\rho}^{\text{sem}}_j)}{\|\bar{\rho}^{\text{sem}}_i\|_F \|\bar{\rho}^{\text{sem}}_j\|_F} \in [0, 1].$$
3. Замороженный учитель кодирует те же текстовые окна $e_i$ с **онлайн-центрированием** (EMA-среднее $\mu_{\text{teacher}}$, чтобы гарантированно исключить конус):
   $$\tilde{e}_i = \frac{e_i - \mu_{\text{teacher}}}{\|e_i - \mu_{\text{teacher}}\|_2}, \qquad S^{\text{teach}}_{ij} = \langle \tilde{e}_i, \tilde{e}_j \rangle.$$
4. По всем внедиагональным парам $(i \neq j)$ минимизируем:
   $$\mathcal{L}_{\text{platonic}} = (1 - \text{Pearson}(S^{\text{stud}}, S^{\text{teach}})) + \lambda_{\text{mse}} \cdot \text{MSE}\big(S^{\text{stud}}, \text{clamp}(S^{\text{teach}}, 0, 1)\big).$$
   - `1 - Pearson` выравнивает относительную геометрию (ранги и кластеры) инвариантно к сдвигу/масштабу.
   - `MSE(..., clamp(0, 1))` задаёт физический зазор в $[0, 1]$ (синонимы $\to 0.7\text{–}0.85$, случайные пары $\to 0.1$).

### 2.2. Суммарный лосс и страховки
$$\mathcal{L} = \underbrace{\mathcal{L}_{\text{Phase2\_dec}}(\tilde{V})}_{\text{CE words + slot\_pad + radar}} + \underbrace{\mathcal{L}_{\text{Phase1\_geo}}(V_0)}_{\text{kl + rank + prior + uniformity}} + \lambda_{\text{plat}} \mathcal{L}_{\text{platonic}}(V_{0,:96}) + \lambda_{\text{anc}} \mathcal{L}_{\text{anchor}}(V_0, V_{\text{init}}).$$

**Страховки:**
- **Режим Б (15% сэмплов, `noise=0`):** случайные токены `randperm` без контекста — 4-слойный декодер не может угадать токен по контексту и жёстко удерживает декодируемость.
- **Изоляция градиента `NoiseRadarHead`:** `V_tilde.detach()` на входе радара (отдельный расчёт лосса радара), чтобы энкодер не обманывал радар искажением норм.
- **Опциональный якорь $\mathcal{L}_{\text{anchor}} = 1 - \text{Sim}_{\text{Gr}}(V_0, V_{\text{init}})$:** проверяем в A/B, насколько можно улучшить семантику с минимальным дрейфом от исходного пространства (для лёгкого warm-start ядра Phase 3).

---

## 3. Критерии успеха эксперимента

Сравниваем «ДО» (step_19500) vs «ПОСЛЕ» скриптом [eval_jepa_platonic_alignment.py](../../scripts/eval_jepa_platonic_alignment.py):
1. **Точность декодирования не деградировала:** `acc/words_clean >= 98%`, `acc/words_regime_b >= 95%`, `radar/mae_cell <= 0.05`.
2. **Семантика выросла кратно:**
   - `1A-RU / 1A-EN R@1`: с `5–8%` $\to$ $\ge 45\text{–}65\%$ (с учётом token-wise `0:96`);
   - `1B R@1`: с `20%` $\to$ $\ge 65\text{–}80\%$, резкий рост `1B Win%`;
   - `1C RU <-> EN R@1`: с `36.7%` $\to$ $\ge 75\text{–}90\%$.
3. **Спектр остался здоровым:** `rk_eff >= 4.5`, `eff_dim_96 >= 35`, `mean_rand_cell_sim <= 0.25` (нет схлопывания в конус!).
4. **Измерен дрейф пространства:** `Sim_Gr(V_new, V_init)` до и после Orthogonal Procrustes (покажет стоимость доадаптации Phase 3).
