-- 1. Negara bagian mana yang pesanannya paling sering terlambat? (minimal 500 pesanan)
-- Temuan: Maranhao (MA) paling sering terlambat, 19,67%, lebih dari dua kali rata-rata 8,11%.
-- Dari sisi jumlah, Rio de Janeiro (RJ) lebih besar: 13,47% dari 12.350 pesanan.
select
  customer_state,
  count(*) as jumlah_pesanan,
  round(100.0 * avg((delivered_ts > estimated_ts)::int), 2) as persen_terlambat
from dw.v_model_base
group by customer_state
having count(*) >= 500
order by persen_terlambat desc;

-- 2. Apakah pesanan beda negara bagian lebih sering terlambat?
-- Temuan: Ya. Pesanan antar negara bagian terlambat 9,26%, dalam satu negara bagian 6,06%.
select
  case when customer_state = seller_state then 'Satu negara bagian' else 'Beda negara bagian' end as jenis_rute,
  count(*) as jumlah_pesanan,
  round(100.0 * avg((delivered_ts > estimated_ts)::int), 2) as persen_terlambat
from dw.v_model_base
group by jenis_rute
order by persen_terlambat desc;

-- 3. Di bulan apa keterlambatan paling parah? (minimal 500 pesanan)
-- Temuan: Maret 2018, 21,36%. November 2017 punya pesanan terbanyak (7.288) tapi keterlambatannya
-- 14,31%, jadi ramainya pesanan saja tidak menjelaskan keterlambatan.
select
  to_char(purchase_ts, 'YYYY-MM') as bulan,
  count(*) as jumlah_pesanan,
  round(100.0 * avg((delivered_ts > estimated_ts)::int), 2) as persen_terlambat
from dw.v_model_base
group by bulan
having count(*) >= 500
order by persen_terlambat desc;
