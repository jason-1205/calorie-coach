import math

import joblib
import pandas as pd

model = joblib.load("calorie_model.joblib")

# 학습 데이터의 입력 범위 (이 범위 밖은 계산하지 않음)
AGE = (20, 79)
HEIGHT = (123, 222)
WEIGHT = (36, 132)
DURATION = (1, 30)
HEART_RATE = (67, 128)
BODY_TEMP = (37.1, 41.5)
REFERENCE_MINUTES = 30  # 시간당 계산에 쓰는 기준 운동 시간


def read_number(prompt, minimum, maximum):
    while True:
        try:
            value = float(input(prompt))
        except ValueError:
            print("숫자를 입력해 주세요.")
            continue
        if minimum <= value <= maximum:
            return value
        print(f"{minimum}부터 {maximum}까지의 숫자를 입력해 주세요.")


def read_gender():
    while True:
        answer = input("성별 (m/f): ").strip().lower()
        if answer in ("m", "f"):
            return 0 if answer == "m" else 1
        print("m 또는 f 를 입력해 주세요.")


def read_profile():
    gender = read_gender()
    age = read_number("나이 (20~79): ", *AGE)
    height = read_number("키 cm (123~222): ", *HEIGHT)
    weight = read_number("몸무게 kg (36~132): ", *WEIGHT)
    return gender, age, height, weight


def predict_calories(gender, age, height, weight, duration, heart_rate, body_temp):
    row = pd.DataFrame([{
        "Gender": gender, "Age": age, "Height": height, "Weight": weight,
        "Duration": duration, "Heart_Rate": heart_rate, "Body_Temp": body_temp,
    }])
    return float(model.predict(row)[0])


def feature_1():
    print("\n[기능 1] 소모 칼로리 예측")
    gender, age, height, weight = read_profile()
    duration = read_number("운동 시간 분 (1~30): ", *DURATION)
    heart_rate = read_number("평균 심박수 bpm (67~128): ", *HEART_RATE)
    body_temp = read_number("체온 °C (37.1~41.5): ", *BODY_TEMP)
    kcal = predict_calories(gender, age, height, weight, duration, heart_rate, body_temp)
    print(f"예상 소모 칼로리: 약 {kcal:.0f} kcal (분당 약 {kcal / duration:.1f} kcal)")


def feature_2():
    print("\n[기능 2] 목표 칼로리 달성 역산")
    food_kcal = read_number("먹은 음식 칼로리 kcal (예: 치킨 800): ", 1, 5000)
    gender, age, height, weight = read_profile()
    heart_rate = read_number("현재 운동 심박수 bpm (67~128): ", *HEART_RATE)
    kcal_per_min = predict_calories(gender, age, height, weight,
                                    REFERENCE_MINUTES, heart_rate, 40.2) / REFERENCE_MINUTES
    minutes = math.ceil(food_kcal / kcal_per_min)
    print(f"이 심박수에서 분당 약 {kcal_per_min:.1f} kcal 소모됩니다.")
    print(f"{food_kcal:.0f} kcal를 태우려면 약 {minutes}분 운동해야 합니다.")


def feature_3():
    print("\n[기능 3] 운동 강도별 시간당 소모 칼로리 비교")
    gender, age, height, weight = read_profile()
    low_hr = read_number("저강도 장시간 운동 심박수 bpm (67~128): ", *HEART_RATE)
    high_hr = read_number("고강도 인터벌 운동 심박수 bpm (67~128): ", *HEART_RATE)
    results = []
    for name, hr in [("저강도 장시간", low_hr), ("고강도 인터벌", high_hr)]:
        kcal = predict_calories(gender, age, height, weight, REFERENCE_MINUTES, hr, 40.2)
        per_hour = kcal / REFERENCE_MINUTES * 60
        results.append((name, per_hour))
        print(f"{name}: 시간당 약 {per_hour:.0f} kcal")
    best = max(results, key=lambda r: r[1])
    print(f"시간당 소모량이 더 높은 방식: {best[0]}")


MENU = {"1": feature_1, "2": feature_2, "3": feature_3}


if __name__ == "__main__":
    print("=== 운동 칼로리 계산기 ===")
    print("1) 소모 칼로리 예측  2) 목표 칼로리 역산  3) 강도별 비교  q) 종료")
    while True:
        choice = input("\n기능 선택 (1/2/3/q): ").strip().lower()
        if choice == "q":
            break
        if choice in MENU:
            MENU[choice]()
        else:
            print("1, 2, 3, q 중에서 골라 주세요.")