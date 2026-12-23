-- Cek hasil pemuatan. Bandingkan dengan angka di README.
select 'staging.orders' as tabel, count(*) from staging.orders
union all select 'dw.fact_orders', count(*) from dw.fact_orders
union all select 'dw.fact_order_items', count(*) from dw.fact_order_items
union all select 'dw.dim_customer', count(*) from dw.dim_customer
union all select 'dw.dim_seller', count(*) from dw.dim_seller
union all select 'dw.dim_product', count(*) from dw.dim_product
union all select 'dw.dim_geo_zip', count(*) from dw.dim_geo_zip
union all select 'dw.v_model_base', count(*) from dw.v_model_base;

-- Tingkat keterlambatan pada basis model (proyek lama: sekitar 8%).
select round(100.0 * avg((delivered_ts > estimated_ts)::int), 2) as persen_terlambat
from dw.v_model_base;

-- Item yang produknya tidak ada di dim_product (harus 0).
select count(*) as item_tanpa_produk
from dw.fact_order_items fi left join dw.dim_product p using (product_id)
where p.product_id is null;
