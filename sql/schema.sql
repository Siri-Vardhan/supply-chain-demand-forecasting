-- SQL schema definition for forecasting and inventory data
CREATE TABLE IF NOT EXISTS products (
    product_id INTEGER PRIMARY KEY,
    product_name TEXT,
    category TEXT,
    unit_cost REAL,
    unit_price REAL
);

CREATE TABLE IF NOT EXISTS locations (
    location_id INTEGER PRIMARY KEY,
    location_name TEXT,
    region TEXT
);

CREATE TABLE IF NOT EXISTS demand_history (
    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
    date DATE NOT NULL,
    product_id INTEGER NOT NULL,
    location_id INTEGER NOT NULL,
    demand INTEGER,
    promotion_flag INTEGER,
    price REAL,
    FOREIGN KEY (product_id) REFERENCES products(product_id),
    FOREIGN KEY (location_id) REFERENCES locations(location_id)
);
