from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime, ForeignKey
from sqlalchemy.orm import sessionmaker, declarative_base
import pandas as pd
import numpy as np
import joblib
import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb

app = Flask(__name__)
app.secret_key = 'housing_2025'
app.config['PROPAGATE_EXCEPTIONS'] = True
app.config['TIMEOUT'] = 3600

# ================================
# 数据库定义
# ================================
Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    username = Column(String(50), unique=True)
    password_hash = Column(String(255))
    role = Column(String(20), default="user")

class House(Base):
    __tablename__ = "houses"
    house_id = Column(Integer, primary_key=True)
    # USA
    longitude = Column(Float, nullable=True)
    latitude = Column(Float, nullable=True)
    housing_median_age = Column(Float, nullable=True)
    total_rooms = Column(Float, nullable=True)
    total_bedrooms = Column(Float, nullable=True)
    population = Column(Float, nullable=True)
    households = Column(Float, nullable=True)
    median_income = Column(Float, nullable=True)
    ocean_proximity = Column(String, nullable=True)
    # CHINA
    area_sqm = Column(Float, nullable=True)
    room_num = Column(Integer, nullable=True)
    hall_num = Column(Integer, nullable=True)
    bathroom_num = Column(Integer, nullable=True)
    floor_total = Column(Integer, nullable=True)
    build_year = Column(Integer, nullable=True)
    orientation = Column(String, nullable=True)
    floor_level = Column(String, nullable=True)
    decoration = Column(String, nullable=True)
    # RUSSIA
    geo_lat = Column(Float, nullable=True)
    geo_lon = Column(Float, nullable=True)
    region = Column(Integer, nullable=True)
    building_type = Column(Integer, nullable=True)
    level = Column(Integer, nullable=True)
    levels = Column(Integer, nullable=True)
    rooms = Column(Integer, nullable=True)
    kitchen_area = Column(Float, nullable=True)
    object_type = Column(Integer, nullable=True)

class Model(Base):
    __tablename__ = "models"
    model_id = Column(Integer, primary_key=True)
    model_type = Column(String(50))
    version = Column(String(20))
    scene = Column(String(10))
    rmse = Column(Float)
    r2 = Column(Float)
    train_time = Column(DateTime, default=datetime.datetime.now)

class Prediction(Base):
    __tablename__ = "predictions"
    pred_id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    house_id = Column(Integer, ForeignKey("houses.house_id"))
    pred_value = Column(Float)
    pred_unit = Column(String(10))
    pred_time = Column(DateTime, default=datetime.datetime.now)

# ================================
# 数据库初始化
# ================================
engine = create_engine("sqlite:///housing.db", connect_args={"check_same_thread": False})
Session = sessionmaker(bind=engine)
db_session = Session()
Base.metadata.create_all(engine)

def init_users():
    if not db_session.query(User).filter_by(username="admin").first():
        db_session.add(User(username="admin", password_hash="admin123", role="admin"))
    if not db_session.query(User).filter_by(username="user1").first():
        db_session.add(User(username="user1", password_hash="user123", role="user"))
    db_session.commit()

init_users()

# ================================
# 路由
# ================================
@app.route('/register')
def show_register():
    return render_template('register.html')

@app.route("/api/register", methods=["POST"])
def register():
    data = request.json
    username = data.get("username")
    password = data.get("password")
    if not username or not password:
        return jsonify({"status": "fail", "msg": "Username and password cannot be empty"})
    exist = db_session.query(User).filter_by(username=username).first()
    if exist:
        return jsonify({"status": "fail", "msg": "Username already exists"})
    new_user = User(username=username, password_hash=password)
    db_session.add(new_user)
    db_session.commit()
    return jsonify({"status": "success", "msg": "registered successfully"})

@app.route('/')
def login_page():
    return render_template('login.html')

@app.route('/admin')
def admin_page():
    return render_template('admin.html')

@app.route('/user')
def user_page():
    return render_template('user.html')

@app.route('/api/login', methods=['POST'])
def login():
    data = request.json
    user = db_session.query(User).filter_by(
        username=data['username'],
        password_hash=data['password']
    ).first()
    if not user:
        return jsonify({"status": "fail"})
    return jsonify({
        "status": "success",
        "role": user.role,
        "username": user.username
    })

# ================================
# 训练接口：混合模型 RF + LR 残差
# ================================
@app.route('/api/train', methods=['POST'])
def train():
    data = request.json
    scene = data['scene']
    model_type = "Hybrid_RF_LR"
    version = data['version']

    try:
        if scene == "USA":
            df = pd.read_csv("housing.csv")
            cols = ["longitude", "latitude", "housing_median_age", "total_rooms",
                    "total_bedrooms", "population", "households", "median_income",
                    "ocean_proximity", "median_house_value"]
            df = df[cols].dropna()
            df["ave_rooms"] = df["total_rooms"] / df["households"]
            df["ave_bedrms"] = df["total_bedrooms"] / df["households"]
            X = df[["longitude", "latitude", "housing_median_age", "population",
                    "households", "median_income", "ave_rooms", "ave_bedrms", "ocean_proximity"]].copy()
            y = df["median_house_value"].copy()
            enc = OneHotEncoder(sparse_output=False, drop="first")
            cat = enc.fit_transform(X[["ocean_proximity"]])
            cat_df = pd.DataFrame(cat, columns=enc.get_feature_names_out(["ocean_proximity"]))
            X = X.drop("ocean_proximity", axis=1).reset_index(drop=True)
            X = pd.concat([X, cat_df], axis=1)
            joblib.dump(enc, f"enc_USA.pkl")

        elif scene == "CHINA":
            df = pd.read_csv("china_housing.csv")
            cols = ["area_sqm", "room_num", "hall_num", "bathroom_num",
                    "floor_total", "build_year", "orientation", "floor_level",
                    "decoration", "total_price(w)"]
            df = df[cols].dropna()
            X = df[["area_sqm", "room_num", "hall_num", "bathroom_num",
                    "floor_total", "build_year", "orientation", "floor_level",
                    "decoration"]].copy()
            y = df["total_price(w)"].copy()
            enc = OneHotEncoder(sparse_output=False, drop="first", handle_unknown='ignore')
            cat_cols = ["orientation", "floor_level", "decoration"]
            cat_data = enc.fit_transform(X[cat_cols])
            cat_df = pd.DataFrame(cat_data, columns=enc.get_feature_names_out(cat_cols))
            X = X.drop(cat_cols, axis=1).reset_index(drop=True)
            X = pd.concat([X, cat_df], axis=1)
            joblib.dump(enc, f"enc_CHINA.pkl")

        elif scene == "RUSSIA":
            df = pd.read_csv("russia_housing.csv")
            f = ["geo_lat", "geo_lon", "region", "building_type", "level", "levels", "rooms", "area", "kitchen_area", "object_type"]
            X = df[f].copy()
            y = df["price"] / 10000
            enc = OneHotEncoder(sparse_output=False, drop="first", handle_unknown='ignore')
            cat = enc.fit_transform(X[["region", "building_type", "object_type"]])
            cat_df = pd.DataFrame(cat, columns=enc.get_feature_names_out(["region", "building_type", "object_type"]))
            X = X.drop(["region", "building_type", "object_type"], axis=1)
            X = pd.concat([X, cat_df], axis=1)
            joblib.dump(enc, f"enc_RUSSIA.pkl")

        # 混合模型训练
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        base_model = RandomForestRegressor(n_estimators=10, max_depth=6, random_state=42)
        base_model.fit(X_train, y_train)
        base_pred_train = base_model.predict(X_train)
        residuals = y_train - base_pred_train
        residual_model = LinearRegression()
        residual_model.fit(X_train, residuals)

        base_pred_test = base_model.predict(X_test)
        residual_pred_test = residual_model.predict(X_test)
        final_pred = base_pred_test + residual_pred_test

        rmse = np.sqrt(mean_squared_error(y_test, final_pred))
        r2 = r2_score(y_test, final_pred)

        joblib.dump(base_model, f"Base_RF_{scene}_{version}.pkl")
        joblib.dump(residual_model, f"Residual_LR_{scene}_{version}.pkl")

        db_session.add(Model(model_type=model_type, version=version, scene=scene, rmse=rmse, r2=r2))
        db_session.commit()

        return jsonify({"status": "success", "rmse": rmse, "r2": r2})

    except Exception as e:
        return jsonify({"status": "error", "msg": str(e)})

# ================================
# 预测接口：混合模型预测
# ================================
# ================================
# 预测接口（✅ 最简版：直接调用已有的 RF + LR）
# ================================
@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json
    user = db_session.query(User).filter_by(
        username=data['username'],
        password_hash=data['password']
    ).first()
    if not user:
        return jsonify({"status": "fail"})

    scene = data['scene']
    d = data['data']

    try:
        model_rf = joblib.load(f"RandomForest_{scene}_v1.pkl")
        model_lr = joblib.load(f"LinearRegression_{scene}_v1.pkl")
        enc = joblib.load(f"enc_{scene}.pkl")

        if scene == "USA":
            df = pd.DataFrame([d])
            df["ave_rooms"] = df["total_rooms"] / df["households"]
            df["ave_bedrms"] = df["total_bedrooms"] / df["households"]
            X = df[["longitude", "latitude", "housing_median_age", "population", "households", "median_income",
                    "ave_rooms", "ave_bedrms", "ocean_proximity"]].copy()
            cat = enc.transform(X[["ocean_proximity"]])
            cat_df = pd.DataFrame(cat, columns=enc.get_feature_names_out(["ocean_proximity"]))
            X = X.drop("ocean_proximity", axis=1).reset_index(drop=True)
            X = pd.concat([X, cat_df], axis=1)

            pred_rf = model_rf.predict(X)[0]
            pred_lr = model_lr.predict(X)[0]
            pred = float(pred_rf + pred_lr)
            unit = "million US dollars"
            house = House(longitude=d["longitude"], latitude=d["latitude"], housing_median_age=d["housing_median_age"],
                          population=d["population"], households=d["households"], median_income=d["median_income"],
                          ocean_proximity=d["ocean_proximity"])

        elif scene == "CHINA":
            df = pd.DataFrame([d])
            cat_cols = ["orientation", "floor_level", "decoration"]
            cat_data = enc.transform(df[cat_cols])
            cat_df = pd.DataFrame(cat_data, columns=enc.get_feature_names_out(cat_cols))
            X = df.drop(cat_cols, axis=1)
            X = pd.concat([X, cat_df], axis=1)

            pred_rf = model_rf.predict(X)[0]
            pred_lr = model_lr.predict(X)[0]
            pred = float(pred_rf + pred_lr)
            unit = "ten thousand yuan"
            house = House(area_sqm=d["area_sqm"], room_num=d["room_num"], hall_num=d["hall_num"],
                          bathroom_num=d["bathroom_num"], floor_total=d["floor_total"], build_year=d["build_year"],
                          orientation=d["orientation"], floor_level=d["floor_level"], decoration=d["decoration"])

        elif scene == "RUSSIA":
            df = pd.DataFrame([d])
            cat_cols = ["region", "building_type", "object_type"]
            cat_data = enc.transform(df[cat_cols])
            cat_df = pd.DataFrame(cat_data, columns=enc.get_feature_names_out(cat_cols))
            X = df.drop(cat_cols, axis=1)
            X = pd.concat([X, cat_df], axis=1)

            pred_rf = model_rf.predict(X)[0]
            pred_lr = model_lr.predict(X)[0]
            pred = float(pred_rf + pred_lr)
            unit = "thousand rubles"
            house = House(geo_lat=d["geo_lat"], geo_lon=d["geo_lon"], region=d["region"],
                          building_type=d["building_type"], level=d["level"], levels=d["levels"], rooms=d["rooms"],
                          kitchen_area=d["kitchen_area"], object_type=d["object_type"])

        db_session.add(house)
        db_session.flush()
        db_session.add(Prediction(user_id=user.id, house_id=house.house_id, pred_value=round(pred, 2), pred_unit=unit))
        db_session.commit()

        return jsonify({"status": "success", "price": round(pred, 2), "unit": unit})

    except Exception as e:
        print("ERROR:", e)
        return jsonify({"status": "error", "msg": str(e)})

# ================================
# 记录与模型列表
# ================================
@app.route('/api/records')
def records():
    rs = db_session.query(Prediction).all()
    return jsonify([{"price": r.pred_value, "unit": r.pred_unit, "time": r.pred_time.strftime("%Y-%m-%d %H:%M")} for r in rs])

@app.route("/api/history", methods=["POST"])
def history():
    data = request.json
    user = db_session.query(User).filter_by(
        username=data["username"], password_hash=data["password"]
    ).first()
    if not user: return jsonify([])
    records = db_session.query(Prediction).filter_by(user_id=user.id).order_by(Prediction.pred_id.desc()).all()
    return jsonify([{"pred_value": r.pred_value, "pred_unit": r.pred_unit} for r in records])

@app.route('/api/model_list')
def model_list():
    data = db_session.query(Model).all()
    return jsonify([{"scene": i.scene, "model_type": i.model_type, "rmse": i.rmse, "r2": i.r2} for i in data])

if __name__ == '__main__':
    app.run(debug=True, port=5000)