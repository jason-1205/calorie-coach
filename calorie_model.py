import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split

# 1. 데이터 읽기: exercise.csv와 calories.csv를 User_ID 기준으로 합치기
exercise = pd.read_csv("exercise.csv")
calories = pd.read_csv("calories.csv")
data = pd.merge(exercise, calories, on="User_ID")

# 2. 전처리: 성별을 숫자로 바꾸고, 필요 없는 열 빼기
data["Gender"] = data["Gender"].map({"male": 0, "female": 1})
X = data[["Gender", "Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp"]]
y = data["Calories"]

# 3. 학습 데이터와 테스트 데이터 나누기 (80% : 20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. 모델 1: 선형 회귀 (기준선)
linear = LinearRegression()
linear.fit(X_train, y_train)
linear_pred = linear.predict(X_test)
print("선형 회귀  MAE:", round(mean_absolute_error(y_test, linear_pred), 2),
      " R2:", round(r2_score(y_test, linear_pred), 4))

# 5. 모델 2: 그래디언트 부스팅 (하이퍼파라미터 튜닝 포함)
gbr_search = GridSearchCV(
    GradientBoostingRegressor(random_state=42),
    {"n_estimators": [100, 300], "learning_rate": [0.05, 0.1]},
    cv=5,
)
gbr_search.fit(X_train, y_train)
gbr_pred = gbr_search.predict(X_test)
print("그래디언트 부스팅  MAE:", round(mean_absolute_error(y_test, gbr_pred), 2),
      " R2:", round(r2_score(y_test, gbr_pred), 4))
print("그래디언트 부스팅 최적 설정:", gbr_search.best_params_)

# 6. 더 좋은 모델 고르기 (교차검증 점수 기준) 후 저장
linear_cv_score = cross_val_score(LinearRegression(), X_train, y_train, cv=5).mean()
if gbr_search.best_score_ >= linear_cv_score:
    final_model = gbr_search.best_estimator_
    print("최종 모델: 그래디언트 부스팅")
else:
    final_model = linear
    print("최종 모델: 선형 회귀")

joblib.dump(final_model, "calorie_model.joblib")
print("모델 저장 완료: calorie_model.joblib")
