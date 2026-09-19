-- ==============================================================================
-- STOCKOUT-AWARE RETAIL DEMAND & SUPPLY CHAIN ANALYTICS (SQL SUITE)
-- Purpose: Advanced business intelligence, window functions, and lost demand analytics.
-- Compatible with: DuckDB, PostgreSQL, BigQuery, Snowflake, MySQL 8.0+
-- ==============================================================================

-- ------------------------------------------------------------------------------
-- QUERY 1: Top SKUs by Estimated Lost Demand
-- Business Purpose: Identify products losing the highest volume due to stockout censoring.
-- Demonstrates: CTEs, Conditional Aggregation, DENSE_RANK() Window Function
-- ------------------------------------------------------------------------------
SELECT 
    product_id,
    first_category_id,
    ROUND(SUM(sale_amount), 2) AS observed_sales,
    ROUND(SUM(recovered_demand), 2) AS estimated_latent_demand,
    ROUND(SUM(lost_sales_units), 2) AS estimated_lost_demand_units,
    ROUND(SUM(lost_sales_units) * 100.0 / NULLIF(SUM(recovered_demand), 0), 2) AS lost_demand_pct,
    DENSE_RANK() OVER (ORDER BY SUM(lost_sales_units) DESC) AS lost_demand_rank
FROM retail_demand_train
GROUP BY product_id, first_category_id
ORDER BY lost_demand_rank ASC
LIMIT 10;


-- ------------------------------------------------------------------------------
-- QUERY 2: Highest Stockout Stores (Store Fleet Severity Analysis)
-- Business Purpose: Benchmark store locations with the highest out-of-stock hours.
-- Demonstrates: Multi-metric grouping, conditional rates, ranking
-- ------------------------------------------------------------------------------
SELECT 
    store_id,
    COUNT(*) AS total_sku_days,
    COUNT(DISTINCT product_id) AS total_skus,
    ROUND(AVG(stock_hour6_22_cnt), 2) AS avg_stockout_hours_per_day,
    ROUND(SUM(CASE WHEN stock_hour6_22_cnt > 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS stockout_incidence_rate_pct,
    ROUND(SUM(CASE WHEN stock_hour6_22_cnt >= 8 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS severe_stockout_rate_pct,
    ROUND(SUM(lost_sales_units), 2) AS total_store_lost_demand_units,
    DENSE_RANK() OVER (ORDER BY AVG(stock_hour6_22_cnt) DESC) AS stockout_severity_rank
FROM retail_demand_train
GROUP BY store_id
ORDER BY stockout_severity_rank ASC;


-- ------------------------------------------------------------------------------
-- QUERY 3: Highest Stockout Categories (Category Vulnerability & Availability)
-- Business Purpose: Identify product categories suffering from chronic supply shortages.
-- Demonstrates: Multi-level aggregation, on-shelf capacity ratios, DENSE_RANK()
-- ------------------------------------------------------------------------------
SELECT 
    first_category_id,
    COUNT(*) AS total_sku_days,
    COUNT(DISTINCT product_id) AS active_products_count,
    ROUND(SUM(sale_amount), 2) AS category_observed_sales,
    ROUND(SUM(recovered_demand), 2) AS category_recovered_demand,
    ROUND(SUM(lost_sales_units), 2) AS category_lost_demand,
    ROUND(SUM(CASE WHEN stock_hour6_22_cnt > 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS category_stockout_rate_pct,
    ROUND(AVG(active_capacity_ratio) * 100.0, 2) AS avg_on_shelf_availability_pct,
    DENSE_RANK() OVER (ORDER BY SUM(lost_sales_units) DESC) AS category_risk_rank
FROM retail_demand_train
GROUP BY first_category_id
ORDER BY category_risk_rank ASC;


-- ------------------------------------------------------------------------------
-- QUERY 4: High-Demand Products with Frequent Stockouts (Critical Shortage Matrix)
-- Business Purpose: Filter high-velocity SKUs that frequently stock out to prioritize replenishment.
-- Demonstrates: Multi-tier CASE classification, CTEs, filtering on compound criteria
-- ------------------------------------------------------------------------------
WITH product_metrics AS (
    SELECT 
        product_id,
        first_category_id,
        ROUND(AVG(recovered_demand), 2) AS avg_daily_latent_demand,
        ROUND(SUM(sale_amount), 2) AS total_sales,
        ROUND(SUM(lost_sales_units), 2) AS total_lost_demand,
        ROUND(AVG(stock_hour6_22_cnt), 2) AS avg_stockout_hours,
        ROUND(SUM(CASE WHEN stock_hour6_22_cnt > 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) AS stockout_frequency_pct
    FROM retail_demand_train
    GROUP BY product_id, first_category_id
)
SELECT 
    product_id,
    first_category_id,
    avg_daily_latent_demand,
    total_sales,
    total_lost_demand,
    stockout_frequency_pct,
    avg_stockout_hours,
    CASE 
        WHEN avg_daily_latent_demand >= 1.5 AND stockout_frequency_pct >= 40.0 THEN 'High Priority: Critical Shortage'
        WHEN avg_daily_latent_demand >= 1.0 AND stockout_frequency_pct >= 30.0 THEN 'Medium Priority: Frequent Stockout'
        ELSE 'Normal Monitoring'
    END AS replenishment_urgency_tier
FROM product_metrics
WHERE avg_daily_latent_demand >= 0.8 AND stockout_frequency_pct >= 25.0
ORDER BY avg_daily_latent_demand DESC, stockout_frequency_pct DESC
LIMIT 15;


-- ------------------------------------------------------------------------------
-- QUERY 5: Highest Stockout Estimated Revenue Impact
-- Business Purpose: Translate lost physical units into lost dollar revenue & gross margin.
-- Demonstrates: Financial modeling in SQL, CTEs, monetary ranking
-- ------------------------------------------------------------------------------
WITH sku_financial_impact AS (
    SELECT 
        product_id,
        first_category_id,
        ROUND(SUM(sale_amount), 2) AS observed_sales_units,
        ROUND(SUM(recovered_demand), 2) AS recovered_demand_units,
        ROUND(SUM(lost_sales_units), 2) AS lost_demand_units,
        -- Applying retail benchmark unit price ($4.50) and 35% gross margin
        ROUND(SUM(lost_sales_units) * 4.50, 2) AS estimated_lost_gross_revenue_dollars,
        ROUND(SUM(lost_sales_units) * 4.50 * 0.35, 2) AS estimated_lost_gross_margin_dollars
    FROM retail_demand_train
    GROUP BY product_id, first_category_id
)
SELECT 
    product_id,
    first_category_id,
    observed_sales_units,
    recovered_demand_units,
    lost_demand_units,
    estimated_lost_gross_revenue_dollars,
    estimated_lost_gross_margin_dollars,
    DENSE_RANK() OVER (ORDER BY estimated_lost_gross_revenue_dollars DESC) AS revenue_impact_rank
FROM sku_financial_impact
ORDER BY revenue_impact_rank ASC
LIMIT 10;
