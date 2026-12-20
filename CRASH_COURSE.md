# AutovalueAI Crash Course (Beginner's Guide)

No machine learning background? No problem. This guide explains **every step** we took, **every number** we got, and **what every evaluation score means** in plain, everyday English.

---

## 1. What Is This Project? (The 30-Second Version)

We built a **used-car price predictor**.

You give it basic details about a car:
- Brand (e.g., Toyota)
- Model (e.g., Corolla Cross)
- Year made (e.g., 2022)
- Mileage / kilometers run (e.g., 25,000 km)
- Engine size in cc (e.g., 1800 cc)
- Fuel type (e.g., Hybrid, Octane)
- Transmission (Automatic or Manual)

And it predicts: **How much should this car cost in Philippine Pesos (₱)?**

To teach the computer how car prices work, we showed it **thousands of real used-car listings** from `data/UsedCarInfo.csv`, let 7 different machine learning models compete, picked the best one, and saved it to `models/best_model_bundle.joblib`.

---

## 2. Every Step We Did (Explained Simply)

### Step 0: Setup & Config
We imported our Python tools, set our file folders, and defined a few key rules:
- **Currency conversion (`BDT_TO_PHP = 0.515`)**: The original dataset prices are in Bangladeshi Taka (`Tk`), so we multiplied them by `0.515` to convert them to PHP.
- **Random seed (`RANDOM_STATE = 42`)**: Locks randomness so we get the **exact same results** every time we re-run the notebook.
- **Rare-car cutoff (`RARE_MIN_FREQ = 10`)**: If a brand or model appears fewer than 10 times in training, we label it `"Other"`.
- **Ultra-luxury cap (`ULTRALUX_CAP_PHP = 15M`)**: Used in Experiment B to remove the 22 most expensive cars above ₱15 million.
- **Tie-breaker (`RMSE_TIEBREAK_TOL = 0.01`)**: If two models are within 1% of the same RMSE score, the one with the lower MAE wins.

---

### Step 1: Load & Clean the Data
Raw data from the internet is almost always messy. When we loaded `UsedCarInfo.csv`, it had **5,997 rows** and **0 blank cells** — *but* some values were clearly wrong:
- Prices went from **₱23,787** (too cheap for a real car) all the way to **₱54,075,000**.
- Mileage went from **0 km** to **950,000 km**.
- Engine size started at **50 cc** (that's a scooter, not a car!).

We also cleaned up messy text (extra spaces, merging `"Other model"` into `"Other Model"`) and used a careful pattern to pull the engine size (`1000cc`) from the end of dirty text strings so manufacturing years wouldn't accidentally get glued onto it.

Then we removed **121 bad rows (2.0%)**, leaving **5,876 clean listings** saved to `data/processed/used_cars_clean.csv`:

| Rule | Rows Removed | Plain-English Reason |
|---|---:|---|
| Duplicate listings | **104** | Same exact car posted multiple times with a slightly edited title |
| Non-car listing | **1** | A 2026 Suzuki 150cc motorcycle listed at Tk 75k |
| Too old / typo year | **1** | A Kia K9 listed as manufactured in 1961 |
| Impossible cheap price | **2** | Vezel at Tk 46k and Axio at Tk 145k |
| 10x high price typo | **11** | Seller likely typed an extra zero (price > 5× the model's normal median) |
| Low price typo | **2** | Seller likely missed a zero (price < 0.2× similar-year cars of the same model) |

Two extra smart cleanups we did:
- **4 weird engine sizes** (too small, too big, or pure electric) were turned into blanks (`NaN`) so we could safely fill them later using only the training data.
- **`car_age` was dropped** because it's literally just `2026 - year_of_manufacture` (exact duplicate information).
- **Fuel type flags**: Instead of keeping 35 messy text combinations like `"Hybrid, Octane"`, we turned fuel into 7 simple **0/1 (No/Yes) switches**: `is_octane`, `is_hybrid`, `is_petrol`, `is_cng`, `is_lpg`, `is_diesel`, `is_electric` (plus `is_manual` for transmission).

---

### Step 2: Explore the Data (EDA)
EDA means **looking at charts before training a model** so there are no surprises. Here's what we found:

1. **Prices are heavily lopsided (skewed).**
   - Most cars cost around ₱1M–₱3M, while a tiny tail goes up to ₱54M (skew = **10.22**).
   - When we take the **logarithm (`log1p`)** of price, the chart becomes a clean bell-like curve (skew = **0.13**). Models learn *much* better from balanced curves than lopsided ones.
2. **Only 22 cars cost more than ₱15M** (~0.37% of the dataset).
   - That tiny handful of luxury cars (Rolls-Royce, G-Class, Vogue, LX 600, etc.) can heavily distort error scores.
3. **What moves the price most?** (Pearson correlation `r`, from `-1` to `+1`; closer to `1` or `-1` means a stronger relationship)
   - `year_of_manufacture`: **`+0.70`** (newer car → much higher price)
   - `energy_capacity_cc`: **`+0.59`** (bigger engine → higher price)
   - `is_cng`: **`-0.45`** (CNG cars tend to be older & cheaper; CNG correlates **`-0.61`** with year)
   - `kilometers_run_num`: **`-0.34`** (more mileage → lower price)
   - Fuel/transmission alone (`is_petrol` `+0.19`, `is_hybrid` `+0.15`, `is_manual` `-0.09`) have weaker direct effects.
4. **Huge brand & model imbalance.**
   - **Toyota alone is 88.5%** of the entire dataset!
   - Out of **166 car models**, **102 appear fewer than 5 times**, and **124 appear fewer than 10 times**.
   - Only **54 cars (0.92%)** are manual transmission.

---

### Step 3: Fair Setup & Preventing "Data Leakage"
Before training any model, we split our data into two groups:
- **80% Training set** — the textbook the model studies from.
- **20% Test set** — the final exam the model has **never seen before**.

We used a **stratified split** on price bins so both the training set and test set have a fair mix of cheap, mid-range, and expensive cars.

> **What is "Data Leakage"?**
> Imagine letting a student peek at the final exam answers while studying. They'll get a fake 100% score, then fail in the real world.
> To prevent leakage, **every** preparation rule learns from the **training set only**:
> - **Median imputation:** Fill the 4 blank engine sizes with the *training* median.
> - **Rare-category grouping:** Any brand/model with `< 10` rows in *training* becomes `"Other"`.
> - **One-Hot Encoding:** Turns text categories (like `brand = Toyota`) into 0/1 columns so math models can read them. Test columns are aligned to match training columns.
> - **Scaling (`StandardScaler`):** Rescales numbers to a similar range so linear models (`LinearRegression`, `Ridge`, `Lasso`) don't get confused by huge mileage numbers vs small year numbers.

---

### Step 4: The 7 Models We Tested (Plain-English Analogies)

| Model | How It Works (Simple Analogy) |
|---|---|
| **LinearRegression** | Draws one straight "best-fit" line/formula combining year, mileage, engine, and brand. Simple, fast, no tuning. |
| **Ridge** | Same straight-line formula, but gently shrinks extreme weights so the model doesn't overreact to noisy features. |
| **Lasso** | Same idea as Ridge, except it can shrink useless feature weights all the way to **0** (built-in feature cleanup). |
| **DecisionTree** | Plays **20 Questions** (*"Is year > 2018? Is cc > 1800?"*). Easy to understand, but one tree can easily memorize noise. |
| **RandomForest** | Asks **hundreds of different Decision Trees** (ours used 300) and averages their guesses. Much steadier and more accurate. |
| **XGBoost** | Builds trees **one after another**, where each new tree focuses specifically on fixing the mistakes of the previous trees. |
| **CatBoost** | Another mistake-fixing tree ensemble, specially designed to handle raw text categories (brand/model/transmission) natively. |

All models were trained to predict **`log1p(price_php)`**, and then we converted their predictions back to normal pesos using **`expm1()`**.

---

### Step 5: Experiment A vs Experiment B (And Why the Winner Flipped!)

We ran the exact same 7-model benchmark **twice**:
- **Run A (Full Clean Data — 5,876 cars):** Includes the 22 ultra-luxury cars above ₱15M.
- **Run B (No Ultra-Luxury — 5,854 cars):** Drops the 22 cars above ₱15M.

#### Run A Results (Full Dataset, with > ₱15M luxury cars)
| Model | RMSE (₱) | MAE (₱) | R² (PHP) | Train R² | MdAPE (%) | RMSE (log) |
|---|---:|---:|---:|---:|---:|---:|
| Lasso | 450,738 | 217,927 | 0.915 | 0.772 | 7.90% | 0.169 |
| **Ridge (Winner)** | **452,238** | **216,534** | **0.914** | **0.777** | **7.88%** | **0.170** |
| LinearRegression | 453,928 | 217,137 | 0.913 | 0.777 | 7.88% | 0.171 |
| RandomForest | 660,569 | 179,810 | 0.817 | 0.953 | **4.74%** | 0.163 |
| CatBoost | 813,233 | 205,855 | 0.722 | 0.954 | 6.24% | **0.162** |
| XGBoost | 1,431,870 | 210,457 | 0.139 | 0.992 | 5.24% | 0.172 |
| DecisionTree | 1,601,813 | 247,753 | -0.078 | 0.994 | 6.34% | 0.212 |

**Wait — why did DecisionTree get a negative R² and XGBoost drop to 0.139 in Run A?**
Because a **single ₱54.1M Rolls-Royce Specter** (brand/model appeared once, `km = 0`) was in training as `"Other"`, while a **₱2.58M GAC EMKOO** (`km = 0`) was in test as `"Other"`. Tree models memorized that `"Other + 2025 + 0 km = ₱54M"` and made a massive mistake on the ₱2.58M car! Because RMSE squares big mistakes, **one giant miss** wrecked their entire PHP RMSE score — even though on everyday cars RandomForest had the **lowest typical error (`4.74%`)**.

#### Run B Results (No Ultra-Luxury, ≤ ₱15M)
| Model | RMSE (₱) | MAE (₱) | R² (PHP) | Train R² | MdAPE (%) | RMSE (log) |
|---|---:|---:|---:|---:|---:|---:|
| **RandomForest (Winner)** | **365,636** | **161,207** | **0.938** | **0.988** | **4.86%** | **0.142** |
| XGBoost | 393,385 | 168,227 | 0.928 | 0.983 | 5.41% | **0.135** |
| CatBoost | 424,085 | 181,932 | 0.916 | 0.959 | 6.23% | 0.140 |
| DecisionTree | 516,559 | 213,214 | 0.876 | 0.984 | 6.64% | 0.188 |
| Ridge | 567,145 | 235,807 | 0.850 | 0.910 | 8.14% | 0.180 |
| LinearRegression | 567,890 | 235,708 | 0.850 | 0.912 | 8.12% | 0.181 |
| Lasso | 568,313 | 237,932 | 0.849 | 0.904 | 8.19% | 0.180 |

**What happened?**
Removing just those **22 extreme luxury cars (0.37% of the data)** let the models focus on the real mainstream/premium market. **RandomForest** crushed every other model in PHP RMSE (**₱366k**), MAE (**₱161k**), R² (**0.938**), and typical percentage error (**4.86%**).

---

### Step 6: Diagnostics — Where RandomForest Shines & Struggles

Breaking down Run B RandomForest's test errors by price range tells the real story:

| Price Range | # Test Cars | MAE (₱) | RMSE (₱) | MdAPE (Typical % Error) | What It Means |
|---|---:|---:|---:|---:|---|
| **Under ₱1M** | 192 | ₱83,249 | ₱150,613 | **7.58%** | Small peso error, but highest % error (older cars vary wildly in condition) |
| **₱1M – ₱3M** | **859** | ₱132,744 | ₱220,412 | **4.42%** | **Sweet spot!** Most of our data is here, so the model is sharpest here |
| **₱3M – ₱6M** | 88 | ₱313,342 | ₱460,829 | 5.08% | Good percentage accuracy, bigger peso swings |
| **Above ₱6M** | 32 | ₱974,622 | ₱1,693,519 | 5.16% | Still ~5% off typically, but 5% of ₱10M is ₱500k+! |

**Top features RandomForest cared about most:**
1. `year_of_manufacture` (biggest factor by far)
2. `energy_capacity_cc` (engine size)
3. `kilometers_run_num` (mileage)
4. `is_cng` (CNG fuel flag)
5. `model_Harrier` (luxury SUV premium)

---

### Step 7: Saving the Model with `joblib`
We saved our winning tuned RandomForest (`n_estimators=300`, `max_depth=25`, `max_features=0.5`, `min_samples_leaf=1`) into:

```
models/best_model_bundle.joblib   (~133.9 MB)
```

We didn't save *just* the model — we saved a **bundle (dictionary)** containing the model **plus** everything needed to prepare new cars the exact same way (`cc_median`, `frequent_values`, `ohe_columns`, `num_cols`, `flag_cols`, `bdt_to_php`, `scaler`, test metrics, and `best_params`). That guarantees future predictions won't break or mismatch columns.

---

### Step 8: Making Predictions
To predict a new car's value (using `predict_price()` in Section 8 of the notebook):
1. Fill missing engine size with the saved training median.
2. Convert fuel type and transmission into the same 0/1 flags.
3. Replace any rare or brand-new brand/model with `"Other"`.
4. Match the exact one-hot columns the model expects.
5. Run `model.predict(X)` (gives a log price) and convert back to PHP with `np.expm1()`.

---

## 3. Evaluation Metrics Cheat Sheet (Plain English)

Think of every metric below as a different way of grading a model's "exam" on the unseen test cars.

### `MAE` — Mean Absolute Error ("Average Miss in Pesos")
- **How it works:** Take how far off each guess is (ignoring `+` or `-`), and average them.
- **Example:** If you miss 2 cars by ₱100,000 and ₱200,000, your `MAE` is **₱150,000**.
- **Our winner (Run B RandomForest):** **`MAE = ₱161,207`**. On average, guesses are off by about ₱161k.
- **Why people like it:** Super easy to understand, and one crazy outlier doesn't ruin it.
- **Lower is better** (0 = perfect).

### `MSE` — Mean Squared Error ("Squared Mistake Score")
- **How it works:** Takes every miss, **squares it**, and averages them.
- **Why square it?** Squaring punishes huge mistakes *severely*: missing by 10× hurts **100×** more!
- **Downside:** The unit becomes **"pesos squared" (₱²)**, which humans can't intuitively read. That's why we almost always take its square root → `RMSE`.
- **Lower is better.**

### `RMSE` — Root Mean Squared Error ("Big-Miss-Sensitive Average Error")
- **How it works:** Square root of `MSE`, so the unit is back in normal **Pesos (₱)**.
- **Example:** Compare two sets of misses:
  - Model 1 misses by `₱100k, ₱100k` → `MAE = ₱100k`, `RMSE = ₱100k`
  - Model 2 misses by `₱0, ₱200k` → `MAE = ₱100k`, `RMSE = ₱141k`
  - Same `MAE`, but Model 2 gets a **worse `RMSE`** because it had a bigger single miss!
- **Our winner (Run B RandomForest):** **`RMSE = ₱365,636`**.
- **Notice:** When `RMSE` is much larger than `MAE` (like `₱366k` vs `₱161k`), it tells you *most* cars are predicted pretty tightly, while a few expensive/unusual cars have much bigger misses.
- **Lower is better.**

### `R²` — R-Squared ("How Much of Price Can We Explain?")
- **How it works:** Measures how much better the model is than just lazily guessing the *average price* for every car.
  - `1.00` (100%) = **Perfect** guesses on every single car.
  - `0.00` (0%) = No better than guessing the average price every time.
  - **Negative** (like Run A DecisionTree's `-0.078`) = Actually **worse** than just guessing the average (caused by extreme misses)!
- **Our winner (Run B RandomForest):** **`R² = 0.938` (93.8%)** — meaning the model explains almost 94% of why car prices vary!
- **Higher is better.**

### `Train R²` vs Test `R²` ("Did It Learn or Just Memorize?")
- **`Train R²`** is the model's score on the *textbook* it studied from.
- **Test `R²`** is its score on the *unseen final exam*.
- If `Train R²` is `0.99` but Test `R²` is `0.14` (like Run A XGBoost!), that's **overfitting** — the model memorized the training data instead of learning general rules.
- In Run B, RandomForest has `Train R² = 0.988` and `Test R² = 0.938` — a small, healthy gap showing strong real-world performance.

### `MdAPE %` — Median Absolute Percentage Error ("Typical % Off")
- **How it works:** Compute the `%` error on every car (`|predicted - actual| / actual × 100`), then take the **middle (median)** value.
- **Why it's awesome:** A ₱100k miss hurts a lot on a ₱500k car (`20%` off) but is tiny on a ₱5M car (`2%` off). Using the **median** ignores rare freak outliers, so it tells you what a *typical* car buyer experiences.
- **Our winner (Run B RandomForest):** **`MdAPE = 4.86%`**. That means for **half of all test cars**, the prediction is within **~5%** of the real price!
- **Lower is better.**

### Log Metrics: `RMSE_log`, `R²_log`, and `MAE_log` ("logMAE")
Since our models actually train on **`log1p(price)`** instead of raw pesos, we also measure errors in **log space**.

- **Why does log space matter?**
  - In raw pesos, being off by ₱100k on a ₱500k car (`20%`) looks the exact same as being off by ₱100k on a ₱10M car (`1%`).
  - In **log space**, differences act like **percentage errors**! So a `0.10` log error means roughly **`~10%` off**, whether the car costs ₱500k or ₱10M.
- **`logMAE` (Mean Absolute Error in log space):** Average size of the miss in log units. Just like regular `MAE`, it doesn't over-punish outliers — a `logMAE` of `0.10` means roughly ~10% average error across the board. *(Note: our notebook tracks `RMSE_log` and `R²_log` plus `MAE_PHP` and `MdAPE_%`, which give the same easy-to-read percentage picture.)*
- **`RMSE_log` (Root Mean Squared Error in log space):** Same idea as `RMSE`, just in log units (~approximate % error, punishing bigger % misses harder).
  - Run B RandomForest: **`0.142`** (~14% RMS error in log space).
  - Notice **XGBoost** actually edged out RandomForest slightly in `RMSE_log` (**`0.135`** vs `0.142`) and `R²_log` (**`0.950`** vs `0.945`), showing how close the top tree models are!
- **`R²_log`:** Same `0`–`1` "explained variance" score, measured on the log-price scale.

### `CV_or_Val_RMSE_log` ("Practice Quiz Score")
- **Cross-Validation (CV)** splits the *training* data into 5 mini-folds. The model trains on 4 folds and practices on the 5th, rotating 5 times so we can pick the best settings (hyperparameters) **without ever peeking at the final test set**.
- Lower is better. For CatBoost, we used a single internal 80/20 validation split of the training set to keep CPU runtime reasonable.

---

## 4. Important Limitations (Be Honest About the Data!)

1. **Currency conversion ≠ Local market prices:** Converting Bangladeshi Taka (`Tk`) to PHP (`× 0.515`) aligns the *currency*, not import taxes, demand, or road laws. Expect real Philippine listings to differ from these predictions.
2. **Very Toyota-heavy:** 88.5% of listings are Toyotas, so the model knows Toyotas far better than European, Korean, or Chinese brands.
3. **Rare/unseen models map to `"Other"`:** A model with fewer than 10 training examples (like `Mitsubishi Xpander`) is treated as `"Other"`, so its estimate is less specific.
4. **No car condition or photos:** The model only sees specs (year, cc, km, fuel, transmission, brand/model) — it can't see dents, flood history, or upgrades.

---

## 5. Quick Glossary

| Term | Plain-English Meaning |
|---|---|
| **Feature** | An input clue we give the model (year, mileage, brand, engine cc, etc.). |
| **Target** | The answer we want the model to predict (`price_php` / `log_price_php`). |
| **Outlier** | An extreme value far away from normal data (like a ₱54M Rolls-Royce or a typo). |
| **Imputation** | Filling in missing values (we filled 4 blank engine sizes with the training median). |
| **One-Hot Encoding** | Turning categories (`brand = Honda`) into 0/1 switches so models can do math on them. |
| **Hyperparameter** | A "settings knob" we tune before training (like how many trees a RandomForest grows). |
| **Overfitting** | Memorizing the training data too closely, causing worse guesses on brand-new cars. |
| **Data Leakage** | Accidentally letting test-set info leak into training, giving unfairly high scores. |
| **Pipeline / Bundle** | Saving the model *together with* its data-prep steps so future predictions stay accurate. |
| **`joblib`** | A Python tool that saves trained models and dictionaries to a file on disk (`.joblib`). |
| **`log1p` / `expm1`** | Pair of math functions that compress huge prices into a smooth curve for training (`log1p`), then convert predictions back to normal pesos (`expm1`). |
