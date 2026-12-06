# 結果まとめ（2026-12-06）

## 環境と条件

- GPU: RTX 4060 Ti 16GB（Windows の画面表示などで常に約 0.9GB 使われているので、空きは約 15GB）
- RAM: ホスト 32GB のうち、WSL2 に 16GB を割り当て（swap なし）
- Ollama v0.40.21（Linux 版を WSL 上で実行）。環境変数は `OLLAMA_DEBUG=1` のみで、ほかはすべてデフォルト（flash attention は llama.cpp 側の `auto`）
- モデル: Unsloth の GGUF（[Modelfile](../models/)）。thinking はデフォルトのまま（オン）
- 計測: [bench/run_bench.py](../bench/run_bench.py) を使用。値は 3 回の中央値（長い文章を入れたケースのみ 1 回）。生成トークン数の上限は 512。生データは [raw.jsonl](raw.jsonl)

## 結果

### Qwen4-35B-A3B UD-Q3_K_XL（MoE、ファイルは 19.4GB + engram 11.5GB）

| num_ctx | 生成 tok/s | 入力 tok/s | VRAM 実使用 | GPU の割合 | RAM（コピー） | RAM（mmap で載っている分） |
|---|---|---|---|---|---|---|
| 4k | **44.2** | 461 | 13.9 GiB | 56% | 1.0 GiB | 10.8 GiB |
| 32k | **42.9** | 450 | 13.9 GiB | 55% | 1.0 GiB | 11.0 GiB |
| 64k | **40.8** | 455 | 13.9 GiB | 54% | 1.0 GiB | 11.0 GiB |
| 128k | **37.5** | 399 | 14.0 GiB | 51% | 1.0 GiB | 11.0 GiB |
| 32k に約 2 万トークンの文章を入れた場合 | **40.2** | 543 | 14.0 GiB | 55% | 1.2 GiB | 10.9 GiB |

### Qwen3.8-27B UD-Q4_K_XL（dense、ファイルは 17.7GB）

| num_ctx | 生成 tok/s | 入力 tok/s | VRAM 実使用 | GPU の割合 | RAM（コピー） | RAM（mmap で載っている分） |
|---|---|---|---|---|---|---|
| 4k | **8.7** | 103 | 14.0 GiB | 83% | 1.0 GiB | 11.0 GiB |
| 32k | **6.8** | 80 | 14.0 GiB | 74% | 1.5 GiB | 11.0 GiB |
| 64k | **4.6** | 61 | 13.4 GiB | 65% | 2.5 GiB | 10.9 GiB |
| 128k | **0.08**（実用不可） | 4 | — | 34/66 層だけ GPU | — | — |
| 32k に約 2 万トークンの文章を入れた場合 | **4.0** | 396 | 13.9 GiB | 74% | 1.6 GiB | 10.9 GiB |

128k はロードはできたものの、warmup（16 トークン）の時点で 0.08 tok/s しか出ず、計測が 1 時間の制限時間内に終わらなかった。この行の値はサーバーログから取った（下の「ログの抜粋」を参照）。

## 分かったこと

1. **Qwen4-35B-A3B は 16GB VRAM で実用的に動く。** 生成速度は 40 tok/s 前後で、128k でも 37 tok/s 出る。VRAM の使用量はコンテキストを伸ばしてもほぼ変わらない（KV キャッシュは 4k で 100MiB、32k で 800MiB と小さい）
2. **Qwen3.8-27B は「動く」が速くはない。** 4k で 8.7 tok/s。コンテキストを伸ばすほど KV キャッシュが VRAM を取り、そのぶん層が CPU 側に移されて遅くなる。64k で 4.6 tok/s、128k は実用にならない
3. **Ollama は何も設定しなくても、MoE をうまく分けて置いている。** Ollama は内部で llama.cpp の `llama-server` を起動し、GPU への振り分けを llama.cpp の自動調整（fit）に任せている。fit は VRAM が足りないとき、まず MoE の expert を CPU 側に回す。llama.cpp の `--n-cpu-moe` に当たる処理を、自動でやっていることになる
4. **Qwen4 の engram（11GB）は、何も設定しなくても GPU の外に置かれる。** CPU 側に mmap され（`lazy read enabled`）、使う部分だけが読まれる。Unsloth が llama.cpp で推奨している `-ot per_layer_token_embd=CPU` の設定は、Ollama では不要だった
5. **生成中にも SSD からの読み込みが出ている。** 1 回（512 トークン）あたり数十〜数百 MB。WSL の RAM 16GB に対して、CPU 側に置かれたファイル（Qwen4 では engram 11GB + expert 約 4GB）が収まりきらず、一部を SSD から読み直していると考えられる。それでも Qwen4 は 40 tok/s 出ている。Qwen3.8 の 128k は、KV キャッシュ 4GB が RAM を取ったことで、この読み直しが毎トークン起きる状態になったとみられる

## 注意点

- SSD の読み込み量はシステム全体の値（`/proc/vmstat` の `pgpgin`）。ロード中の読み込み量（22〜35GiB）はファイルサイズより多いが、原因は未確認
- 「32k に約 2 万トークン」のケースは、`--fill 0.8` で 32k の 8 割を埋めるつもりだったが、1 トークン = 4 文字という見積もりが外れて、実際は約 63%（20,7xx トークン）になった
- [raw-during-download.jsonl](raw-during-download.jsonl) は Qwen4 のダウンロード中に Qwen3.8 を測った参考値。ダウンロードが page cache を奪い合っていた可能性があるので、上の表には使っていない

## ログの抜粋

Qwen4（4k）のロード時。engram が CPU 側に mmap され、入りきらない分の expert が CPU に回されている:

```
common_params_fit_impl: projected to use 18035 MiB of device memory vs. 15221 MiB of free device memory
common_params_fit_impl: getting device memory data with all MoE tensors moved to system memory:
common_params_fit_impl: set ngl_per_device[0].(n_layer, n_part, overflow_type)=(41, 11, UP), id_dense_start=0
add: tensor per_layer_token_embd.weight (size = 10986 MiB) lazy read enabled
load_tensors: offloaded 42/42 layers to GPU
load_tensors:        CUDA0 model buffer size = 13688.19 MiB
load_tensors:   CPU_Mapped model buffer size = 10986.57 MiB
llama_kv_cache:      CUDA0 KV buffer size =    80.00 MiB
llama_kv_cache:      CUDA0 KV buffer size =    20.00 MiB
```

Qwen3.8（128k）のロードと warmup:

```
load_tensors: offloaded 34/66 layers to GPU
llama_kv_cache:        CPU KV buffer size =  4096.00 MiB
llama_kv_cache:      CUDA0 KV buffer size =  4096.00 MiB
slot print_timing: id  0 | task 0 | prompt eval time =    7341.00 ms /    31 tokens (  236.81 ms per token,     4.22 tokens per second)
slot print_timing: id  0 | task 0 |        eval time =  176791.05 ms /    16 tokens (11786.07 ms per token,     0.08 tokens per second)
```
