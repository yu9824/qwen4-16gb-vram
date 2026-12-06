# 用語と設定の意味

このリポジトリで出てくる言葉や設定を、短く説明する。

## メモリの置き場所

- **VRAM**: GPU に付いているメモリ。モデルが全部ここに載ると一番速い。RTX 4060 Ti は 16GB だが、Windows の画面表示などが常に約 0.9GB 使っているので、実際に使えるのは約 15GB
- **RAM**: CPU 側のメモリ。VRAM に入りきらない部分はここに置かれ、そこは CPU で計算するので遅くなる。WSL に割り当てているのは 16GB
- **SSD**: ストレージ。RAM よりさらに遅い。生成中に毎回 SSD から読むことになると大幅に遅くなる
- **mmap**: ファイルを丸ごと読み込まず、必要になった部分だけ SSD から読む仕組み。一度読んだ部分は page cache に残る
- **page cache**: OS が、最近読んだファイルの中身を空いている RAM に置いておく仕組み。空きが減ると捨てられ、次に必要になったら SSD から読み直す

## モデルとファイル

- **GGUF**: Ollama や llama.cpp が使うモデルのファイル形式
- **分割 GGUF**: 大きいモデルを `-00001-of-00002.gguf` のように複数のファイルに分けたもの。Ollama の Modelfile では `FROM ./model-*.gguf` とまとめて指定できる
- **量子化（例: UD-Q4_K_XL）**: 重みを少ないビット数に丸めて、ファイルを小さくすること
  - `Q` の後の数字がビット数の目安（Q3 ≒ 3bit、Q4 ≒ 4bit）。小さいほど軽いが精度は落ちる
  - `UD-` は Unsloth Dynamic。重要な層だけビット数を多めに残す Unsloth 独自の方式
  - `IQ` は同じビット数でも精度を上げた方式。末尾の `_S` / `_M` / `_XL` は同じ系統の中での大きさ
- **dense / MoE**: dense は毎回すべての重みを使うモデル（Qwen3.8-27B）。MoE（Mixture of Experts）は多数の「専門家（expert）」を持ち、1 トークンごとに一部だけを使うモデル。Qwen4-35B-A3B は 35B のうち約 3B だけを使う（A3B = Active 3B）。使わない expert は遅いメモリに置いても影響が小さい
- **engram（n-gram 埋め込み）**: Qwen4 が持つ巨大な辞書のような表（UD-Q3_K_XL では 11.5GB）。1 トークンあたり 16 行しか読まないので、GPU の外に置いても遅くなりにくいとされている。テンソル名は `per_layer_token_embd`

## Ollama の設定

- **`num_ctx`（コンテキスト長）**: 一度に扱えるトークン数（入力 + 出力の合計）。大きくするほど KV キャッシュが増え、VRAM を使う。Ollama v0.40.21 では、VRAM が 16GB の環境のデフォルトは 4096
- **KV キャッシュ**: 読んだ文章の途中の計算結果を取っておく領域。`num_ctx` の分だけ、モデルのロード時に確保される。そのため VRAM の使用量は、実際に入力した長さではなく `num_ctx` で決まる
- **thinking（思考モード）**: 答える前に「考える過程」のトークンを書き出すモード。Qwen3.8 も Qwen4 もデフォルトでオン。1 トークンを書く速さはオン・オフでほぼ変わらず、変わるのは答えが出るまでのトークン数（待ち時間）
- **`num_predict`**: 1 回に書き出すトークン数の上限。ベンチでは固定して条件を揃える
- **サンプリング設定（`temperature`、`top_p`、`top_k` など）**: 次の言葉を選ぶときのランダムさの調整。意味は各 Modelfile のコメントに書いてある
- **Ollama の中身**: Ollama v0.40 系は、内部で llama.cpp の `llama-server` を起動して推論させている。GPU に載せる層の数（`-ngl`）は渡しておらず、GPU と CPU への振り分けは llama.cpp の自動調整に任せている
- **`LLAMA_ARG_*` 環境変数**: `llama-server` のオプションを環境変数で指定する方法。`ollama serve` に付けておくと、Ollama が起動する `llama-server` にも引き継がれる可能性がある（Ollama の公式な設定ではない）。例: `LLAMA_ARG_OVERRIDE_TENSOR="per_layer_token_embd=CPU"` は「engram を CPU 側に置く」という意味

## 計測値（`bench/run_bench.py` の出力）

- **gen_tps（生成速度）**: 答えを書き出す速さ [tok/s]。`ollama run --verbose` の `eval rate` と同じで、よく「◯◯ tok/s」と言われるのはこの値。体感の速さはほぼこれで決まる（目安: 10 tok/s 以上あれば、人が読む速さに追いつく）
- **prompt_tps**: 入力を読み込む速さ [tok/s]（`prompt eval rate`）。長い文章を渡したときに効いてくる
- **vram_gib**: VRAM の実際の使用量。モデルを載せる前の値（Windows が使っている分）を差し引いたピーク値
- **gpu_pct**: モデル全体のうち GPU に載った割合（`ollama ps` の表示と同じ）
- **rss_anon_gib**: 推論プロセスが RAM にコピーして持っている量
- **rss_file_gib**: mmap で使っているファイルのうち、いま RAM（page cache）に載っている量
- **ssd_load_gib / ssd_gen_mib**: ロード中、生成 1 回の間に、それぞれ SSD から読んだ量。生成中の値が 0 に近ければ、SSD は使わずに RAM と VRAM だけで動いている
