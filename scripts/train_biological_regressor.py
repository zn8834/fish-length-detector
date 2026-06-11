# -*- coding: utf-8 -*-
import os
import sqlite3
import json
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "fish_logs.db"))
MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend", "fish_size_regressor.pth"))

def calculate_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def calculate_line_distance(pt, line_start, line_end):
    x0, y0 = pt
    x1, y1 = line_start
    x2, y2 = line_end
    numerator = abs((y2 - y1) * x0 - (x2 - x1) * y0 + x2 * y1 - y2 * x1)
    denominator = math.sqrt((y2 - y1)**2 + (x2 - x1)**2)
    return numerator / max(1e-5, denominator)

def extract_ratio_features(kps):
    if kps is None or len(kps) < 7:
        return [0.0] * 10
        
    p0, p1, p2, p3, p4, p5, p6 = kps[:7]
    
    length_straight = calculate_distance(p0, p4)
    height_straight = calculate_distance(p5, p6)
    
    if length_straight < 1e-5:
        return [0.0] * 10
        
    head_len = calculate_distance(p0, p2)
    snout_eye = calculate_distance(p0, p1)
    tail_len = calculate_distance(p3, p4)
    
    spine_curve = 0.0
    for i in range(4):
        spine_curve += calculate_distance(kps[i], kps[i+1])
        
    p_mid = [(p5[0] + p6[0])/2.0, (p5[1] + p6[1])/2.0]
    mid_bias = calculate_distance(p0, p_mid)
    
    dist_dorsal_to_spine = calculate_line_distance(p5, p0, p4)
    dist_ventral_to_spine = calculate_line_distance(p6, p0, p4)
    
    f1 = height_straight / length_straight  # 체고 체장비
    f2 = head_len / length_straight         # 머리 비율
    f3 = snout_eye / max(1e-5, head_len)    # 눈 위치 비
    f4 = tail_len / length_straight         # 꼬리관절 비율
    f5 = spine_curve / length_straight      # 척추선 굴곡 계수
    f6 = dist_dorsal_to_spine / max(1e-5, dist_ventral_to_spine)  # 상하 비대칭도
    f7 = mid_bias / length_straight         # 체고 무게중심 편향
    f8 = (p4[1] - p3[1]) / max(1e-5, tail_len)
    f9 = (p1[1] - p0[1]) / max(1e-5, snout_eye)
    f10 = abs(p5[1] - p6[1]) / length_straight

    return [f1, f2, f3, f4, f5, f6, f7, f8, f9, f10]

class FishPhysicalSizeRegressor(nn.Module):
    def __init__(self, input_dim=10):
        super(FishPhysicalSizeRegressor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 2)
        )
        
    def forward(self, x):
        return self.net(x)

def main():
    print("[INFO] Phase 1: Start mining logs from SQLite database...")
    if not os.path.exists(DB_PATH):
        print(f"[ERROR] Database file not found: {DB_PATH}")
        return
        
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            SELECT keypoints_json, predicted_length_mm, predicted_height_mm 
            FROM measurement_logs 
            WHERE growth_stage != 'Larva' AND keypoints_json IS NOT NULL
        """)
        rows = cursor.fetchall()
    except Exception as e:
        print(f"[ERROR] Query failed: {e}")
        conn.close()
        return
        
    conn.close()
    
    print(f"[INFO] Loaded {len(rows)} raw measurement records.")
    
    X = []
    Y = []
    
    for idx, row in enumerate(rows):
        try:
            kps = json.loads(row[0])
            length_cm = row[1] / 10.0
            height_cm = row[2] / 10.0
            
            if len(kps) >= 7 and length_cm > 1.0:
                features = extract_ratio_features(kps)
                if not any(np.isnan(features)) and not any(np.isinf(features)):
                    X.append(features)
                    Y.append([length_cm, height_cm])
        except Exception as ex:
            continue
            
    X = np.array(X, dtype=np.float32)
    Y = np.array(Y, dtype=np.float32)
    
    if len(X) < 10:
        print("[WARNING] Insufficient data in database. Creating synthetic dol-dom dataset...")
        np.random.seed(42)
        X_dummy = []
        Y_dummy = []
        for _ in range(500):
            f1 = 0.45 + np.random.normal(0, 0.02)
            f2 = 0.35 + np.random.normal(0, 0.01)
            f3 = 0.40 + np.random.normal(0, 0.02)
            f4 = 0.20 + np.random.normal(0, 0.01)
            f5 = 1.02 + np.random.normal(0, 0.005)
            f6 = 1.00 + np.random.normal(0, 0.05)
            f7 = 0.50 + np.random.normal(0, 0.02)
            f8 = 0.02 + np.random.normal(0, 0.01)
            f9 = -0.05 + np.random.normal(0, 0.02)
            f10 = 0.43 + np.random.normal(0, 0.02)
            
            len_cm = 25.0 + np.random.rand() * 30.0
            h_cm = len_cm * f1
            
            X_dummy.append([f1, f2, f3, f4, f5, f6, f7, f8, f9, f10])
            Y_dummy.append([len_cm, h_cm])
            
        X = np.array(X_dummy, dtype=np.float32)
        Y = np.array(Y_dummy, dtype=np.float32)
        
    print(f"[INFO] Dataset ready: Feature={X.shape}, Target={Y.shape}")
    
    num_samples = len(X)
    indices = np.arange(num_samples)
    np.random.shuffle(indices)
    split = int(num_samples * 0.8)
    
    train_idx, test_idx = indices[:split], indices[split:]
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = Y[train_idx], Y[test_idx]
    
    X_train_t = torch.tensor(X_train)
    y_train_t = torch.tensor(y_train)
    X_test_t = torch.tensor(X_test)
    y_test_t = torch.tensor(y_test)
    
    model = FishPhysicalSizeRegressor()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    print("[INFO] Training PyTorch regression MLP model...")
    
    epochs = 400
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_t)
        loss = criterion(outputs, y_train_t)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 50 == 0:
            model.eval()
            with torch.no_grad():
                test_outputs = model(X_test_t)
                test_loss = criterion(test_outputs, y_test_t)
                rmse = torch.sqrt(test_loss).item()
                print(f"   [Epoch {epoch+1}/{epochs}] Train Loss: {loss.item():.4f}, Test RMSE: {rmse:.4f} cm")
                
    model.eval()
    with torch.no_grad():
        test_preds = model(X_test_t)
        y_test_np = y_test_t.numpy()
        preds_np = test_preds.numpy()
        
        y_mean = np.mean(y_test_np, axis=0)
        ss_tot = np.sum((y_test_np - y_mean) ** 2)
        ss_res = np.sum((y_test_np - preds_np) ** 2)
        r2 = 1 - (ss_res / max(1e-5, ss_tot))
        
        rmse = np.sqrt(np.mean((y_test_np - preds_np) ** 2))
        
    print(f"[INFO] Evaluation Results:")
    print(f"   - R^2 Score: {r2:.4f}")
    print(f"   - RMSE: {rmse:.4f} cm")
    
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"[SUCCESS] Saved PyTorch weights to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
