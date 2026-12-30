bash
target/release/teen6 train \
  --source dewiki_100mb.txt \
  --hidden 512 \
  --layers 16 \
  --ssd \
  --dstate 16 \
  --chunk 128 \
  --eta-core 1.5e-4 \
  --max-tokens 94371840 \
  --budget 94371840 \
  --save-every 10000000 \
  --save dewiki_h512_L16.bin
Verwende Code mit Vorsicht.
If you'd like, we can:
• Run a quick 1-minute head-to-head test (--max-tokens 2000000) comparing h512 L16 vs h768 L12 on your 9070 XT to check actual tok/s and early CE
• Set up the clean wikiextractor + jq pipeline so your 100 MB file has zero XML/JSON overhead.
KI-Antworten können Fehler enthalten. Weitere Informationen

what do you gues how long does it take

My best estimate is roughly 15 to 35 minutes for the full 94.3 million bytes (--hidden 512 --layers 16 --ssd --chunk 128) on your RX 9070 XT.
Here is how that breaks down based on the numbers in the teen6 README:

1. The Baseline Math

• Integrated GPU reference (from README): At L=1, hidden=512, chunk=128 (--ssd), a much weaker integrated AMD GPU (radv) hits ~23,200 tok/s.
• Layer scaling penalty: The README shows that adding layers in --ssd scales throughput roughly as:
	• L=1 → 1.00×
	• L=2 → 0.62×
	• L=4 → 0.37×
	• Extrapolating out to L=16, the sequential dispatch overhead drops per-layer efficiency to roughly ~0.12×–0.18× of L=1 on an integrated GPU (~3,000–4,000 tok/s).
• The RX 9070 XT boost: Your 9070 XT has vastly faster compute, memory bandwidth, and higher clock speeds than an integrated GPU, which shrinks the actual kernel execution time to near zero—leaving you mostly bound by CPU-to-Vulkan dispatch latency. That should put your real-world speed around 45,000 to 90,000+ tok/s.

2. Estimated Wall-Clock Time (for 94.37M tokens)

• Conservative (~45k tok/s): ~35 minutes
• Realistic (~70k tok/s): ~22 minutes
• Best-case (~100k+ tok/s): ~15 minutes

Quick Way to Know for Sure in 10 Seconds

You don't have to guess—teen6 prints a live [train] status line with exact tok/s and an eta H:MM:SS countdown after the first few thousand tokens. Just keep in mind what the README notes: the printed tok/s uses an exponential moving average (EMA) that starts ~40% low and stabilizes after ~15–20 ticks (~2,000–3,000 tokens), so check the ETA after about 10 seconds of running.
(Tip: If the ETA says over an hour because L=16 is hitting Vulkan dispatch overhead on your CPU/driver, bumping --chunk 128 to --chunk 256 will nearly double your speed immediately.)
