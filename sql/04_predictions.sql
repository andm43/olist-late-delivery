-- Hasil prediksi model. Jalankan dulu: python -m src.predict

-- 1. Pesanan mana yang dinilai model paling berisiko terlambat? (Maret-Mei 2018)
-- Temuan: 8 dari 10 pesanan dengan skor tertinggi memang terlambat.
select order_id, risk_score, risk_rank, actual_late
from dw.predictions
where test_period = 'Mar-May 2018'
order by risk_rank
limit 10;

-- 2. Berapa persen keterlambatan yang tertangkap kalau 20% pesanan paling berisiko dicek?
-- Temuan: Pada Maret-Mei 2018, mengecek 20% pesanan paling berisiko menangkap 50,8% keterlambatan.
-- Memilih acak hanya menangkap sekitar 20%.
select
  test_period,
  count(*) filter (where flagged) as ditandai,
  count(*) filter (where flagged and actual_late) as tepat,
  count(*) filter (where actual_late) as total_terlambat,
  round(100.0 * count(*) filter (where flagged and actual_late)
        / count(*) filter (where actual_late), 1) as persen_tertangkap
from dw.predictions
group by test_period
order by persen_tertangkap desc;
