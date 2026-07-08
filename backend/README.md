# cabin-rec-demo 后端说明

这是智慧客舱推荐系统 Demo 的 FastAPI 后端，当前包含三类推荐：

- 影视推荐：MovieLens 1M + LightGCN。
- 餐食推荐：Food.com Recipes and Interactions + LightGCN，推荐时会按食客过敏原过滤食材。
- 音乐推荐：Million Song Dataset Taste Profile + LightGCN，歌曲名称和作者来自 `unique_tracks.txt`。

后端目录：

```text
D:\recommend_system_sql\cabin-rec-demo\backend
```

## 1. 启动后端

```powershell
cd D:\recommend_system_sql\cabin-rec-demo\backend
python -m pip install -r requirements.txt
python -m pip install -r requirements-db.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

健康检查：

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
```

## 2. 数据集路径

项目默认读取这些目录：

```dotenv
CABIN_REC_MOVIELENS_DIR=../../data/ml-1m
CABIN_REC_FOOD_DATASET_DIR=../../data/food-com
CABIN_REC_MUSIC_DATASET_DIR=../../data/msd-taste-profile
```

本地实际文件应包含：

```text
D:\recommend_system_sql\data\food-com\RAW_recipes.csv
D:\recommend_system_sql\data\food-com\RAW_interactions.csv
D:\recommend_system_sql\data\msd-taste-profile\train_triplets.txt.zip
D:\recommend_system_sql\data\msd-taste-profile\unique_tracks.txt
```

如果 Food.com 文件不存在，后端会自动使用 `backend\data\food_items.json` 和 `backend\data\diners.json` 做演示 fallback。

## 3. 使用 MySQL 的流程

### 3.1 启动 MySQL 服务

用管理员 PowerShell 执行：

```powershell
Get-Service MySQL80
Start-Service MySQL80
```

如果服务名不是 `MySQL80`，先查看真实服务名：

```powershell
Get-Service *mysql*
```

### 3.2 创建数据库和用户

```powershell
mysql -u root -p
```

进入 MySQL 后执行：

```sql
CREATE DATABASE IF NOT EXISTS cabin_rec CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER IF NOT EXISTS 'cabin_rec'@'localhost' IDENTIFIED BY 'cabin_rec_123456';
GRANT ALL PRIVILEGES ON cabin_rec.* TO 'cabin_rec'@'localhost';
FLUSH PRIVILEGES;
```

### 3.3 建表

PowerShell 不支持 Bash 的 `<` 输入重定向，使用：

```powershell
cd D:\recommend_system_sql\cabin-rec-demo\backend
cmd /c "mysql -u cabin_rec -pcabin_rec_123456 cabin_rec < sql\001_schema.sql"
```

### 3.4 导入 MovieLens 数据

```powershell
cd D:\recommend_system_sql\cabin-rec-demo\backend
python scripts\import_movielens_to_mysql.py
```

导入完成后，保持 `backend\.env`：

```dotenv
CABIN_REC_USE_DB=true
CABIN_REC_DB_URL=mysql+pymysql://cabin_rec:cabin_rec_123456@127.0.0.1:3306/cabin_rec?charset=utf8mb4
```

## 4. 推荐与检测接口

影视：

- `GET /api/health`
- `GET /api/debug/evaluate-sample`
- `GET /api/debug/training-metrics`
- `POST /api/recommendations/{passenger_id}`

餐食：

- `GET /api/food/status`
- `GET /api/food/debug/evaluate-sample`
- `POST /api/food/recommendations/{diner_id}`

音乐：

- `GET /api/music/status`
- `GET /api/music/debug/evaluate-sample`
- `POST /api/music/recommendations/{listener_id}`

检测页中的 Accuracy 按用户给定方式计算，即 `Precision@N = hit_items / recommended_items`。

## 5. 重新训练 LightGCN

影视：

```powershell
cd D:\recommend_system_sql\cabin-rec-demo\backend
python scripts\train_domain_lightgcn.py --domain movie --data-dir D:\recommend_system_sql\data\ml-1m --device cpu
```

餐食：

```powershell
cd D:\recommend_system_sql\cabin-rec-demo\backend
python scripts\train_domain_lightgcn.py --domain food --data-dir D:\recommend_system_sql\data\food-com --max-items 30000 --min-user-interactions 5 --min-item-interactions 10 --device cpu
```

音乐：

```powershell
cd D:\recommend_system_sql\cabin-rec-demo\backend
python scripts\train_domain_lightgcn.py --domain music --data-dir D:\recommend_system_sql\data\msd-taste-profile --max-users 30000 --max-items 30000 --max-interactions 2000000 --min-user-interactions 10 --min-item-interactions 20 --device cpu
```

训练输出：

- `backend\data\lightgcn_model.pt`
- `backend\data\food_lightgcn_model.pt`
- `backend\data\music_lightgcn_model.pt`
- 对应的 `*_metrics.json`
