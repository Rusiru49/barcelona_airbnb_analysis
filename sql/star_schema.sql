-- ============================================================
-- Star schema for Barcelona Airbnb analytics (DuckDB)
--
-- Grain of the fact table: one row per (listing, calendar date).
-- This grain lets us answer both point-in-time questions (current price,
-- current occupancy) and time-series questions (seasonality, weekend
-- pricing) from the same fact table without re-deriving anything.
--
-- Decision log note: chose a single calendar-grained fact table over
-- separate "listing snapshot" + "calendar" facts because the assignment's
-- key analytical questions (occupancy, seasonal pricing, weekend vs.
-- weekday) are all time-indexed; denormalizing listing attributes into
-- dim_listing keeps the fact table narrow and join-cheap in DuckDB.
-- ============================================================

CREATE OR REPLACE TABLE dim_listing AS
SELECT
    id                                   AS listing_id,
    name,
    property_type,
    room_type,
    accommodates,
    bedrooms,
    beds,
    bathrooms_clean                      AS bathrooms,
    neighbourhood_cleansed                AS neighbourhood,
    neighbourhood_group_cleansed          AS neighbourhood_group,
    latitude,
    longitude,
    host_id,
    price_clean                          AS current_price,
    is_valid_price,
    is_valid_geo,
    price_per_bedroom,
    price_per_guest,
    calculated_host_listings_count
FROM listing_master;

CREATE OR REPLACE TABLE dim_host AS
SELECT DISTINCT
    host_id,
    host_name,
    host_since,
    host_tenure_years,
    host_is_superhost,
    host_listings_count,
    host_total_listings_count,
    host_response_rate,
    host_acceptance_rate,
    host_identity_verified
FROM listing_master;

CREATE OR REPLACE TABLE dim_neighbourhood AS
SELECT
    neighbourhood_cleansed                AS neighbourhood,
    neighbourhood_group_cleansed          AS neighbourhood_group,
    neighbourhood_median_price,
    neighbourhood_listing_count,
    neighbourhood_avg_rating
FROM neighbourhood_aggregates;

CREATE OR REPLACE TABLE dim_date AS
SELECT DISTINCT
    date,
    day_of_week,
    is_weekend,
    EXTRACT(month FROM date)  AS month,
    EXTRACT(year FROM date)   AS year,
    EXTRACT(quarter FROM date) AS quarter
FROM calendar_clean;

CREATE OR REPLACE TABLE fact_calendar AS
SELECT
    c.listing_id,
    c.date,
    c.available,
    c.price_clean          AS nightly_price,
    c.is_weekend,
    c.minimum_nights,
    c.maximum_nights
FROM calendar_clean c;

-- ============================================================
-- Example analytical queries demonstrating the model
-- ============================================================

-- Q1: Average nightly price by neighbourhood and room type
-- SELECT dl.neighbourhood, dl.room_type, ROUND(AVG(fc.nightly_price), 2) AS avg_price
-- FROM fact_calendar fc
-- JOIN dim_listing dl ON fc.listing_id = dl.listing_id
-- WHERE fc.available = false  -- booked/blocked nights, proxy for realized price
-- GROUP BY 1, 2
-- ORDER BY avg_price DESC;

-- Q2: Weekend vs weekday price premium per neighbourhood
-- SELECT dl.neighbourhood,
--        ROUND(AVG(CASE WHEN fc.is_weekend THEN fc.nightly_price END), 2) AS avg_weekend_price,
--        ROUND(AVG(CASE WHEN NOT fc.is_weekend THEN fc.nightly_price END), 2) AS avg_weekday_price
-- FROM fact_calendar fc
-- JOIN dim_listing dl ON fc.listing_id = dl.listing_id
-- GROUP BY 1;

-- Q3: Superhost vs non-superhost average review rating
-- SELECT dh.host_is_superhost, ROUND(AVG(dn.neighbourhood_avg_rating), 2)
-- FROM dim_host dh
-- JOIN dim_listing dl ON dh.host_id = dl.host_id
-- JOIN dim_neighbourhood dn ON dl.neighbourhood = dn.neighbourhood
-- GROUP BY 1;
