# AutovalueAI — 5-Minute Methodology Presentation Script (Taglish)

**Target Time:** ~4:30 – 5:00 minutes  
**Pace:** Calm and clear (~120–130 words per minute)  
**Tip:** Speak naturally—you don't need to memorize every word, just hit the bold numbers and key points.

---

## [0:00 – 0:30] Introduction

> "Good day, Ma'am/Sir! Today we'll present **AutovalueAI**, our used-car price prediction project.  
> Basically, binibigyan mo lang siya ng details ng kotse—like **brand, model, year, mileage, engine size, fuel type, at transmission**—tapos ipre-predict niya kung magkano dapat ang presyo nito in **Philippine Pesos (₱)**.  
> For our methodology, dumaan kami sa limang main steps: **data cleaning, preprocessing, model comparison, evaluation, at model saving**."

---

## [0:30 – 1:15] Step 1: Data Loading & Cleaning

> "First, sa **data cleaning**. Gamit namin ang dataset na `UsedCarInfo.csv` na may **5,997 raw listings**.  
> Since naka-Bangladeshi Taka (`Tk`) ang original prices, kinonvert muna namin ito to **PHP** using `0.515`.  
> Then nilinis namin ang obvious errors—tinanggal namin ang **121 bad rows (2%)**, mostly **104 duplicate listings**, isang motorcycle, isang 1961 typo year, at extreme price typos. After cleaning, we had **5,876 clean rows**.  
> Ginawa rin naming simple **0/1 flags** ang fuel type (like `is_hybrid`, `is_octane`, `is_cng`) at transmission (`is_manual`), and dropped `car_age` since duplicate lang siya ng `year_of_manufacture`."

---

## [1:15 – 2:00] Step 2: EDA & Preventing Data Leakage

> "Next, sa **Exploratory Data Analysis (EDA)**, napansin namin na heavily skewed ang prices—karamihan nasa **₱1M–₱3M**, pero may konting luxury cars na umaabot ng **₱54M**.  
> So nag-apply kami ng **log transformation (`log1p`)** sa target price para mas madaling matuto ang models, tapos kinonvert back to pesos using `expm1()`.  
> Para fair ang evaluation at maiwasan ang **data leakage**, nag-**80/20 stratified split** kami. Lahat ng preprocessing—like filling **4 missing engine sizes** using the median, grouping **rare brands/models (< 10 listings)** into `'Other'`, **one-hot encoding**, and **scaling**—ay ni-learn lang mula sa **training set**."

---

## [2:00 – 3:15] Step 3: Model Training & Experiment A vs B

> "Nag-compare kami ng **7 machine learning models**: **LinearRegression, Ridge, Lasso, DecisionTree, RandomForest, XGBoost, at CatBoost**.  
> Ni-run namin sila **dalawang beses** using the same setup:
> - **Experiment A (Full Dataset — 5,876 cars):** Kasama yung **22 ultra-luxury cars above ₱15M**. Dito, bumagsak ang tree models sa RMSE—for example, isang **₱54.1M Rolls-Royce** at isang **₱2.58M GAC** parehong na-tag as `'Other'`, kaya nagkaroon ng huge single mistake ang trees.
> - **Experiment B (No Ultra-Luxury — 5,854 cars):** Tinanggal namin yung **22 extreme luxury cars (0.37% lang ng data)** para mag-focus ang models sa real mainstream market. Dito, **RandomForest** ang malinaw na nanalo!"

---

## [3:15 – 4:15] Step 4: Results & Key Findings

> "Sa **Experiment B**, eto ang scores ng winning **RandomForest** model sa unseen test set:
> - **`R² = 0.938`** — almost **94%** ng price variation ay nae-explain niya.
> - **`MAE = ₱161,207`** — average error in pesos.
> - **`RMSE = ₱365,636`** — lower than all other models.
> - **`MdAPE = 4.86%`** — ibig sabihin, para sa kalahati ng test cars, nasa **~5%** lang ang layo ng prediction sa totoong presyo!  
> Pinaka-accurate siya sa **₱1M–₱3M range (`4.42%` typical error)** kasi dito pinakamarami ang data.  
> At ang **top features** na pinaka-basehan niya ay: **year of manufacture, engine size (`cc`), mileage (`km`), CNG flag, at `model_Harrier`**."

---

## [4:15 – 5:00] Step 5: Saving the Model & Limitations

> "Finally, sinave namin ang winning RandomForest together with all its preprocessing settings sa **`models/best_model_bundle.joblib`** para ready na for real-time predictions without column mismatches.  
> To be transparent, may **limitations** pa rin kami:
> 1. Currency conversion doesn't reflect local Philippine taxes and market demand.
> 2. **88.5%** ng dataset ay **Toyota**, so mas sanay siya sa Toyota kaysa ibang brands.
> 3. Rare or unseen models map to `'Other'`.
> 4. Walang car condition, dents, or photos sa input—specs lang.  
> That summarizes our methodology. Thank you, and we're ready for your questions!"

---

## Quick Q&A Cheat Sheet (Optional Backup)
- **Bakit RandomForest ang pinili?** Pinakamababa ang PHP `RMSE` (₱366k), `MAE` (₱161k), `MdAPE` (4.86%), at pinakamataas ang `R²` (0.938) sa Experiment B.
- **Bakit nag-log transform (`log1p`)?** Para ma-compress ang skewed prices (skew `10.22` → `0.13`) at mag-act like percentage errors ang differences during training.
- **Ano ang data leakage?** Kapag nakakasilip ang model sa test-set info during training/preprocessing—iniwasan namin ito by fitting everything on the training set only.
