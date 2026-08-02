-- Analysis queries for forecasting and inventory optimization

-- Demand summary by product
SELECT product_id, SUM(demand) AS total_demand
FROM demand_history
GROUP BY product_id
ORDER BY total_demand DESC;

-- Weekly demand trend
SELECT strftime('%Y-%W', date) AS week, SUM(demand) AS weekly_demand
FROM demand_history
GROUP BY week
ORDER BY week;
