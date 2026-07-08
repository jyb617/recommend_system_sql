CREATE TABLE IF NOT EXISTS media_items (
    id INT AUTO_INCREMENT PRIMARY KEY,
    media_code VARCHAR(64) NOT NULL UNIQUE,
    title VARCHAR(255) NOT NULL,
    release_year INT NULL,
    genres_json JSON NOT NULL,
    original_movie_id INT NOT NULL UNIQUE,
    algorithm_item_id INT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_media_original_movie_id (original_movie_id),
    INDEX idx_media_algorithm_item_id (algorithm_item_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS passengers (
    id INT AUTO_INCREMENT PRIMARY KEY,
    passenger_code VARCHAR(64) NOT NULL UNIQUE,
    name VARCHAR(128) NOT NULL,
    seat VARCHAR(64) NOT NULL,
    algorithm_user_id INT NULL,
    gender VARCHAR(16) NULL,
    age INT NULL,
    occupation INT NULL,
    genre_preferences_json JSON NOT NULL,
    persona_label VARCHAR(255) NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_passenger_algorithm_user_id (algorithm_user_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS passenger_histories (
    id INT AUTO_INCREMENT PRIMARY KEY,
    passenger_id INT NOT NULL,
    original_movie_id INT NOT NULL,
    source VARCHAR(64) DEFAULT 'imported',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_history_passenger (passenger_id),
    CONSTRAINT fk_history_passenger FOREIGN KEY (passenger_id) REFERENCES passengers(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS user_ratings (
    id INT AUTO_INCREMENT PRIMARY KEY,
    algorithm_user_id INT NOT NULL,
    original_movie_id INT NOT NULL,
    rating FLOAT NOT NULL,
    rating_timestamp INT NULL,
    is_positive BOOLEAN DEFAULT FALSE,
    INDEX idx_rating_user (algorithm_user_id),
    INDEX idx_rating_movie (original_movie_id),
    INDEX idx_rating_positive (is_positive)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS training_metrics (
    id INT AUTO_INCREMENT PRIMARY KEY,
    model_name VARCHAR(64) DEFAULT 'lightgcn',
    model_version VARCHAR(64) DEFAULT 'v1',
    label VARCHAR(128) NOT NULL,
    mode VARCHAR(64) NOT NULL,
    target VARCHAR(64) NOT NULL,
    metrics_json JSON NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS recommendation_logs (
    id INT AUTO_INCREMENT PRIMARY KEY,
    request_id VARCHAR(64) NOT NULL,
    passenger_code VARCHAR(64) NULL,
    algorithm_user_id INT NULL,
    top_k INT NOT NULL,
    source VARCHAR(64) NOT NULL,
    request_json JSON NOT NULL,
    response_json JSON NOT NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_rec_log_request_id (request_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS model_artifacts (
    id INT AUTO_INCREMENT PRIMARY KEY,
    model_name VARCHAR(64) NOT NULL,
    model_version VARCHAR(64) NOT NULL,
    artifact_path TEXT NOT NULL,
    metrics_path TEXT NULL,
    is_active BOOLEAN DEFAULT TRUE,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
