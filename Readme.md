# Housing Price: MLP-регрессия на TensorFlow/Keras

Учебный проект: сравнение линейных моделей и многослойного перцептрона
на реальном датасете о ценах на жильё. Проверяется гипотеза: даёт ли
нелинейная модель прирост над линейной регрессией на тех же признаках.

Стек: Python, TensorFlow/Keras, scikit-learn, pandas, NumPy, Matplotlib.

---

## Данные

Housing price dataset (Kaggle) - https://www.kaggle.com/datasets/sukhmandeepsinghbrar/housing-price-dataset.

- 21 613 строк, 21 столбец -> после очистки 21 592
- Удаление выбросов по квантилям 0.005/0.995 (price, sqft_living): 21 170
- Целевая переменная: price
- Train / test = 80 / 20 (random_state=310)

Подготовка данных (повторяет первый проект):
- drop(id), dropna(), convert_dtypes()
- waterfront -> boolean
- Feature engineering: was_renovated, update_age
- zipcode сохраняется для target encoding

Target encoding по zipcode:
- mean_zip_price - средняя цена домов в том же zipcode
- Средние считаются только по train, применяются к test (без утечки)
- Новые zipcode в test -> глобальное среднее train

Масштабирование: MinMaxScaler для X (fit только на train, transform на test).
y не масштабируется - метрики сразу в долларах.

---

## Дизайн эксперимента (2x2)

Четыре модели изолируют два независимых эффекта: нелинейность архитектуры
и число используемых признаков.

|  | Линейная | Нелинейная (MLP 64->32 relu) |
|---|---|---|
| 1 признак | m1 | m2 |
| 7 признаков | m3 | m4 |

Признаки:
- Для m1/m2: sqft_living (1 признак)
- Для m3/m4: sqft_living, grade, view, waterfront, was_renovated, update_age, mean_zip_price (7 признаков)

Baseline: предсказание средним значением train (R2 ~ 0, RMSE ~ 299 274).

MLP-архитектура (m2, m4):
- Input -> Dense(64, relu) -> Dropout(0.1) -> Dense(32, relu) -> Dropout(0.1) -> Dense(1)
- Optimizer: Adam (lr = 0.001), loss = MSE
- EarlyStopping(monitor='val_loss', patience=30, min_delta=1e8, restore_best_weights=True)
- epochs=300, batch_size=32

Линейные модели (m1, m3): sklearn.LinearRegression - аналитическое решение,
не градиентный спуск.

---

## Результаты

Метрики на тестовой выборке (single-run):

| Модель | Признаки | Архитектура | Эпох | MAE | RMSE | R2 |
|---|---|---|---:|---:|---:|---:|
| baseline | - | среднее | - | 214 586 | 299 274 | -0.0001 |
| m1 | sqft_living | LinearRegression | - | 162 733 | 226 407 | 0.4276 |
| m2 | sqft_living | MLP 1 -> 64 -> 32 -> 1 | 87 | 162 415 | 226 531 | 0.4270 |
| m3 | 7 признаков | LinearRegression | - | 93 827 | 138 313 | 0.7864 |
| m4 | 7 признаков | MLP 7 -> 64 -> 32 -> 1 | 200 | 92 900 | 137 607 | 0.7885 |

Примечание о стабильности. Линейные модели (m1, m3) детерминированы.
MLP (m2, m4) стохастичны: между запусками с разными seed наблюдается
разброс до ~2 п.п. R2. Для честной оценки MLP нужно усреднять по
нескольким seed (R2 = mean +- std).

---

## Ключевые выводы

### 1. На 1 признаке нелинейность не помогает

m1 -> m2: R2 0.4276 -> 0.4270 (delta = -0.06 п.п.).
MLP с 2 200 параметрами не лучше линейной модели с 2 параметрами - и даже
чуть хуже. Причина: зависимость price ~ sqft_living в этом диапазоне
близка к линейной, а дополнительная ёмкость сети только добавляет шум.

### 2. На 7 признаках MLP даёт +0.21 п.п. - в пределах шума

m3 -> m4: R2 0.7864 -> 0.7885 (delta = +0.21 п.п.).
Разница меньше наблюдавшегося seed-разброса (~2 п.п.), поэтому
статистически не значима. MLP не превосходит линейную модель
на многомерных данных.

### 3. Главный вклад - признаки, не архитектура

m1 -> m3: R2 0.4276 -> 0.7864 (+35.9 п.п.).
Основной прирост даёт набор признаков (площадь + качество + локация),
а не тип модели. Target encoding по zipcode - ключевой фактор.

### 4. MLP не оправдывает сложность на этой задаче

После target encoding по zipcode сильнейший фактор (локация) закодирован
как числовой признак, а оставшиеся зависимости близки к линейным. MLP
просто нечего выучивать сверх того, что уже даёт линейная модель.

### 5. Сравнение с первым проектом

m6 (LinearRegression + TE по zipcode, первый проект): R2 = 0.7771, RMSE ~ 141 250.
m3 (LinearRegression + TE, этот проект): R2 = 0.7864, RMSE ~ 138 313.
m4 (MLP + TE, этот проект): R2 = 0.7885, RMSE ~ 137 607.

Разница между проектами - в split и реализации, но порядок величины тот же.
Линейная модель с target encoding по zipcode почти так же хороша, как MLP.

## Как запустить

```bash
git clone https://github.com/RalldPM/mlp_regression_tensorflow
cd mlp_regression_tensorflow
pip install -r requirements.txt
jupyter notebook mlp_regression.ipynb