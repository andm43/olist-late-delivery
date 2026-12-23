-- Star schema Olist di skema dw, dibangun dari skema staging.
-- Aman dijalankan ulang (drop lalu buat lagi).
-- Jalankan di pgAdmin (Query Tool) pada database olist, setelah `python -m src.load_staging`.

drop schema if exists dw cascade;
create schema dw;

-- Koordinat rata-rata per prefix kode pos (tabel geolocation punya banyak titik per prefix).
create table dw.dim_geo_zip as
select geolocation_zip_code_prefix as zip_prefix,
       avg(geolocation_lat::numeric)::double precision as lat,
       avg(geolocation_lng::numeric)::double precision as lng
from staging.geolocation
group by geolocation_zip_code_prefix;
alter table dw.dim_geo_zip add primary key (zip_prefix);

create table dw.dim_customer as
select customer_id, customer_unique_id,
       customer_zip_code_prefix as zip_prefix, customer_city as city, customer_state as state
from staging.customers;
alter table dw.dim_customer add primary key (customer_id);

create table dw.dim_seller as
select seller_id, seller_zip_code_prefix as zip_prefix, seller_city as city, seller_state as state
from staging.sellers;
alter table dw.dim_seller add primary key (seller_id);

create table dw.dim_product as
select p.product_id,
       coalesce(t.product_category_name_english, nullif(p.product_category_name, ''), 'unknown') as category,
       nullif(p.product_weight_g, '')::numeric as weight_g,
       nullif(p.product_length_cm, '')::numeric * nullif(p.product_height_cm, '')::numeric
         * nullif(p.product_width_cm, '')::numeric as volume_cm3
from staging.products p
left join staging.category_translation t on t.product_category_name = p.product_category_name;
alter table dw.dim_product add primary key (product_id);

create table dw.dim_date as
select to_char(d, 'YYYYMMDD')::int as date_key, d::date as date,
       extract(year from d)::int as year, extract(month from d)::int as month,
       extract(isodow from d)::int as day_of_week
from generate_series('2016-01-01'::date, '2018-12-31'::date, interval '1 day') d;
alter table dw.dim_date add primary key (date_key);

-- Fakta tingkat pesanan.
create table dw.fact_orders as
with pay as (
  select order_id,
         sum(payment_value::numeric) as payment_total,
         max(payment_installments::int) as max_installments,
         (array_agg(payment_type order by payment_value::numeric desc))[1] as payment_type_main
  from staging.order_payments group by order_id
)
select o.order_id, o.customer_id, o.order_status as status,
       to_char(o.order_purchase_timestamp::timestamp, 'YYYYMMDD')::int as purchase_date_key,
       o.order_purchase_timestamp::timestamp as purchase_ts,
       nullif(o.order_estimated_delivery_date, '')::timestamp as estimated_ts,
       nullif(o.order_delivered_customer_date, '')::timestamp as delivered_ts,
       pay.payment_total, pay.max_installments, pay.payment_type_main
from staging.orders o
left join pay on pay.order_id = o.order_id;
alter table dw.fact_orders add primary key (order_id);

-- Fakta tingkat item (satu baris per barang dalam pesanan).
create table dw.fact_order_items as
select i.order_id, i.order_item_id::int as order_item_id, i.product_id, i.seller_id,
       i.price::numeric as price, i.freight_value::numeric as freight
from staging.order_items i;
alter table dw.fact_order_items add primary key (order_id, order_item_id);

-- Basis untuk model: satu baris per pesanan delivered yang punya tanggal tiba.
-- Hanya informasi yang ada saat pesanan dibuat, ditambah delivered_ts untuk membuat target.
create view dw.v_model_base as
with items as (
  select fi.order_id,
         count(*) as n_items,
         count(distinct fi.seller_id) as n_sellers,
         sum(fi.price) as total_price,
         sum(fi.freight) as total_freight,
         sum(p.weight_g) as total_weight_g,
         sum(p.volume_cm3) as total_volume_cm3
  from dw.fact_order_items fi
  join dw.dim_product p on p.product_id = fi.product_id
  group by fi.order_id
),
main_item as (
  select distinct on (fi.order_id) fi.order_id, p.category as main_category, fi.seller_id as main_seller_id
  from dw.fact_order_items fi
  join dw.dim_product p on p.product_id = fi.product_id
  order by fi.order_id, fi.price desc, fi.order_item_id
)
select f.order_id, f.purchase_ts, f.estimated_ts, f.delivered_ts,
       c.state as customer_state, s.state as seller_state,
       gc.lat as customer_lat, gc.lng as customer_lng,
       gs.lat as seller_lat, gs.lng as seller_lng,
       i.n_items, i.n_sellers, i.total_price, i.total_freight, i.total_weight_g, i.total_volume_cm3,
       m.main_category, m.main_seller_id, f.payment_type_main, f.max_installments
from dw.fact_orders f
join items i on i.order_id = f.order_id
join main_item m on m.order_id = f.order_id
join dw.dim_customer c on c.customer_id = f.customer_id
join dw.dim_seller s on s.seller_id = m.main_seller_id
left join dw.dim_geo_zip gc on gc.zip_prefix = c.zip_prefix
left join dw.dim_geo_zip gs on gs.zip_prefix = s.zip_prefix
where f.status = 'delivered' and f.delivered_ts is not null;
