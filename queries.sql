-- Customer Churn Prediction & Retention Analytics — advanced SQLite queries
-- ⚠ SYNTHETIC DATA: runs against data/churn.db built by analysis.py
--    (tables: customers = clean base, predictions = model scores).
-- Every query is executed by tests/test_sql.py.

-- Q1. Overall churn headline: customers, churned, churn rate, revenue.
SELECT COUNT(*) AS customers,
       SUM(churn) AS churned,
       ROUND(100.0 * AVG(churn), 2) AS churn_rate_pct,
       ROUND(SUM(monthly_charges), 2) AS monthly_revenue
FROM customers;

-- Q2. Churn rate by contract type, ranked worst-first (window RANK).
WITH by_contract AS (
    SELECT contract_type, COUNT(*) AS customers, AVG(churn) AS churn_rate,
           AVG(monthly_charges) AS avg_monthly
    FROM customers GROUP BY contract_type
)
SELECT contract_type, customers,
       ROUND(100.0 * churn_rate, 2) AS churn_rate_pct,
       ROUND(avg_monthly, 2) AS avg_monthly_charges,
       RANK() OVER (ORDER BY churn_rate DESC) AS churn_rank
FROM by_contract ORDER BY churn_rank;

-- Q3. Churn by tenure band (CASE bucketing), with share of all churners.
WITH banded AS (
    SELECT CASE WHEN tenure_months <= 6  THEN '0-6'
                WHEN tenure_months <= 12 THEN '7-12'
                WHEN tenure_months <= 24 THEN '13-24'
                WHEN tenure_months <= 48 THEN '25-48'
                ELSE '49+' END AS tenure_band,
           churn
    FROM customers
)
SELECT tenure_band, COUNT(*) AS customers, SUM(churn) AS churned,
       ROUND(100.0 * AVG(churn), 2) AS churn_rate_pct,
       ROUND(100.0 * SUM(churn) / SUM(SUM(churn)) OVER (), 2) AS pct_of_all_churners
FROM banded GROUP BY tenure_band
ORDER BY MIN(CASE tenure_band WHEN '0-6' THEN 1 WHEN '7-12' THEN 2
                             WHEN '13-24' THEN 3 WHEN '25-48' THEN 4 ELSE 5 END);

-- Q4. Churn by payment method vs overall rate (CTE benchmark + difference).
WITH overall AS (SELECT AVG(churn) AS overall_rate FROM customers)
SELECT c.payment_method, COUNT(*) AS customers,
       ROUND(100.0 * AVG(c.churn), 2) AS churn_rate_pct,
       ROUND(100.0 * (AVG(c.churn) - o.overall_rate), 2) AS pp_vs_overall
FROM customers c CROSS JOIN overall o
GROUP BY c.payment_method ORDER BY churn_rate_pct DESC;

-- Q5. Risk-segment economics: customers, observed churn, revenue at risk.
SELECT p.risk_segment, COUNT(*) AS customers,
       ROUND(100.0 * AVG(c.churn), 2) AS observed_churn_pct,
       ROUND(AVG(p.churn_probability), 4) AS avg_predicted_probability,
       ROUND(SUM(c.monthly_charges), 2) AS monthly_revenue,
       ROUND(SUM(c.monthly_charges * p.churn_probability), 2)
           AS expected_monthly_revenue_at_risk
FROM predictions p JOIN customers c ON c.customer_id = p.customer_id
GROUP BY p.risk_segment
ORDER BY CASE p.risk_segment WHEN 'Low' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END;

-- Q6. Top-10 highest-risk customers within each contract type (ROW_NUMBER).
WITH ranked AS (
    SELECT c.customer_id, c.contract_type, c.tenure_months,
           c.monthly_charges, p.churn_probability,
           ROW_NUMBER() OVER (PARTITION BY c.contract_type
                              ORDER BY p.churn_probability DESC) AS rn
    FROM customers c JOIN predictions p ON p.customer_id = c.customer_id
)
SELECT contract_type, rn AS risk_rank_in_contract, customer_id,
       tenure_months, monthly_charges, churn_probability
FROM ranked WHERE rn <= 10 ORDER BY contract_type, rn;

-- Q7. Monthly-charges percentiles (nearest-rank approximation via ROW_NUMBER).
WITH ranked AS (
    SELECT monthly_charges,
           ROW_NUMBER() OVER (ORDER BY monthly_charges) AS rn,
           COUNT(*) OVER () AS n
    FROM customers
)
SELECT MAX(CASE WHEN rn = CAST(0.25 * n AS INTEGER) THEN monthly_charges END) AS p25,
       MAX(CASE WHEN rn = CAST(0.50 * n AS INTEGER) THEN monthly_charges END) AS median,
       MAX(CASE WHEN rn = CAST(0.75 * n AS INTEGER) THEN monthly_charges END) AS p75,
       MAX(CASE WHEN rn = CAST(0.90 * n AS INTEGER) THEN monthly_charges END) AS p90
FROM ranked;

-- Q8. Predicted-probability deciles (NTILE): calibration check per decile.
WITH deciles AS (
    SELECT NTILE(10) OVER (ORDER BY churn_probability) AS decile,
           churn_probability, actual_churn
    FROM predictions
)
SELECT decile, COUNT(*) AS customers,
       ROUND(AVG(churn_probability), 4) AS avg_predicted,
       ROUND(AVG(actual_churn), 4) AS observed_churn_rate
FROM deciles GROUP BY decile ORDER BY decile;

-- Q9. High-value, high-risk save list: top decile of charges AND p >= 0.60.
WITH charge_threshold AS (
    SELECT monthly_charges AS p90_charges FROM (
        SELECT monthly_charges,
               ROW_NUMBER() OVER (ORDER BY monthly_charges) AS rn,
               COUNT(*) OVER () AS n
        FROM customers)
    WHERE rn = CAST(0.90 * n AS INTEGER)
)
SELECT c.customer_id, c.contract_type, c.tenure_months, c.monthly_charges,
       c.support_tickets_6m, p.churn_probability
FROM customers c
JOIN predictions p ON p.customer_id = c.customer_id
CROSS JOIN charge_threshold t
WHERE c.monthly_charges >= t.p90_charges AND p.churn_probability >= 0.60
ORDER BY p.churn_probability DESC LIMIT 25;

-- Q10. Running total of expected revenue at risk, riskiest customers first.
WITH scored AS (
    SELECT c.customer_id, c.monthly_charges * p.churn_probability AS at_risk,
           ROW_NUMBER() OVER (ORDER BY p.churn_probability DESC) AS rn
    FROM customers c JOIN predictions p ON p.customer_id = c.customer_id
)
SELECT rn, customer_id, ROUND(at_risk, 2) AS expected_at_risk,
       ROUND(SUM(at_risk) OVER (ORDER BY rn), 2) AS cumulative_at_risk,
       ROUND(100.0 * SUM(at_risk) OVER (ORDER BY rn)
             / SUM(at_risk) OVER (), 2) AS cumulative_pct_of_total
FROM scored WHERE rn <= 20 OR rn % 500 = 0 ORDER BY rn;

-- Q11. Support-ticket burden vs churn (bucketed), incl. tech-support split.
SELECT CASE WHEN support_tickets_6m = 0 THEN '0'
            WHEN support_tickets_6m <= 2 THEN '1-2'
            WHEN support_tickets_6m <= 4 THEN '3-4'
            ELSE '5+' END AS ticket_bucket,
       tech_support, COUNT(*) AS customers,
       ROUND(100.0 * AVG(churn), 2) AS churn_rate_pct
FROM customers
GROUP BY ticket_bucket, tech_support
ORDER BY ticket_bucket, tech_support;

-- Q12. Contract x internet-service churn matrix with DENSE_RANK of cells.
WITH cells AS (
    SELECT contract_type, internet_service, COUNT(*) AS customers,
           AVG(churn) AS churn_rate
    FROM customers GROUP BY contract_type, internet_service
)
SELECT contract_type, internet_service, customers,
       ROUND(100.0 * churn_rate, 2) AS churn_rate_pct,
       DENSE_RANK() OVER (ORDER BY churn_rate DESC) AS worst_cell_rank
FROM cells ORDER BY worst_cell_rank;
