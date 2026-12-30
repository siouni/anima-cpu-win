# anima-cpu-win

Windows x64環境でGPUを使わずにAnimaの画像生成を行うツールです。  
[anima-cpu](https://github.com/sepiablue-ai/anima-cpu)を個人で実験的にWindowsへ移植したプロジェクトです。

## 主な機能

- AVX2対応のCPU専用画像生成エンジン
- Windows向けネイティブGUIとコマンドライン
- ポジティブ・ネガティブプロンプトによる生成
- Hiresによる2段階生成
- LoRA、SnapRef v3（Character / Style / Duo / Mix等）、LLLiteによる追加条件入力

## 動作環境

- Windows 11 x64
- AVX2 / FMA / F16C / BMI2対応CPU
- メモリ16 GB以上推奨
- [Microsoft Visual C++ 2015–2022 x64ランタイム](https://aka.ms/vs/17/release/vc_redist.x64.exe)

## インストール

1. [Windows x64 AVX2用の配布ZIP](https://github.com/siouni/anima-cpu-win/releases)を展開します。
2. 展開先に `models-win` フォルダを作り、別配布のGGUFを少なくとも1つ配置します。

| モデル | ファイル名 | 利用方法 |
| --- | --- | --- |
| [Anima Turbo v1.2b](https://huggingface.co/siouni/anima-turbo-v1.2b-gguf) | `anima-turbo-v1.2b-q4.gguf` | GUI / CLI |
| [Anima Base v1.0](https://huggingface.co/siouni/anima-base-v1.0-gguf) | `anima-base-v1.0-q4.gguf` | GUI / CLI |
| [Anima Turbo v1.1](https://huggingface.co/vanes430/Anima-Turbo-V1.1-GGUF) | `anima-turbo-v1.1-Q4_K_M.gguf` | CLI |

Turbo v1.1は移植元のanima-cpuで使用されているモデルです。

3. `install-models-win.bat` を実行し、テキストエンコーダー・VAE・軽量VAEを取得します。

3モデルを配置した場合のフォルダ構成：

```text
anima-cpu-win/
  anima-gui.exe
  sd-cli.exe
  models-win/
    anima-turbo-v1.2b-q4.gguf
    anima-base-v1.0-q4.gguf
    anima-turbo-v1.1-Q4_K_M.gguf
    qwen3-q4.gguf
    vae.safetensors
    taew.safetensors
```

## 画像生成

### GUI

`anima-gui.exe` を起動します。  
モデルを選び、プロンプト・ネガティブプロンプト、W/H、STEP、CFG、SEED等を設定して生成します。  
生成結果と所要時間を表示します。

初期保存先はカレントフォルダの `outpts` です。  
通常はPNGだけを保存し、ファイル名は `YYYYMMDD-HHMMSS-001.png` の形式になります。

### CLI

`sd-cli.exe` を直接実行します。

```powershell
.\sd-cli.exe --diffusion-model models-win/anima-turbo-v1.2b-q4.gguf `
  --llm models-win/qwen3-q4.gguf --vae models-win/vae.safetensors `
  --taesd models-win/taew.safetensors --mmap --attn-type flash `
  -p "1girl, solo, portrait, smile" -W 512 -H 512 --steps 4 --cfg-scale 1 `
  --sampling-method euler --scheduler beta -t 4 -s 42 -o image.png
```

`--diffusion-model` で使用するGGUFを指定します。

モデルごとの設定例：

| モデル | STEP | CFG | サンプラー | スケジューラー |
| --- | ---: | ---: | --- | --- |
| Turbo v1.2b | 4 | 1 | Euler | beta |
| Turbo v1.1 | 4 | 1 | Euler | beta |
| Base v1.0 | 30 | 4 | Euler | simple |

全オプションは `.\sd-cli.exe --help` で確認できます。

## 追加機能

### Hires

1パス目の画像サイズから幅・高さを2倍にして仕上げます。
例えば512×512の場合、最終出力は1024×1024です。

CLIでは `--hires --hires-scale 2 --hires-sigmas 0.8,0.0` を指定します。

### SnapRef

参照画像からキャラクターや画風を条件として入力する機能です。  
アダプターの取得は `install-snapref-win.bat` を実行します。

GUIのSnapRef欄で参照モードと画像を設定します。

CLIでは `--snapref models-win/snapref_v3.safetensors`、`--snapref-mode`、`-r` を指定します。

### LoRA

Anima用のLoRAを使用します。

- そのまま使用できる形式：stable-diffusion.cpp互換のsafetensors形式。  
  拡散モデルのテンソル名が `diffusion_model.blocks.*` で、`lora_down / lora_up` または `lora_A / lora_B` の形式です。
- 変換が必要な形式：sd-scripts形式の `lora_unet_blocks_*`、`lora_te_*`。  
  変換にはanima-cpuの [convert_lora.py](https://github.com/sepiablue-ai/anima-cpu/blob/main/tools/convert_lora.py) を利用してください。
  使い方は[anima-cpuのLoRA変換手順](https://github.com/sepiablue-ai/anima-cpu/blob/main/skills/anima-cpu/SKILL.md#3-a-character-lora)を参照してください。

対応形式のLoRAを `models-win/loras/` に配置します。  
例えば `example.safetensors` を強度0.8で使用する場合、プロンプトに `<lora:example:0.8>` を追加します。

CLIでは `--lora-model-dir models-win/loras` を指定します。

### LLLite

ポーズ・線画・深度等の制御画像を条件にする機能です。
アダプターの取得は `install-lllite-win.bat` を実行します。

GUIのLLLite欄でモデルと制御画像を選択します。  
制御画像は別途用意してください。  
Hiresとの同時利用には対応していません。

### 追加モデルの導入

SnapRef・LoRA・LLLiteは、使いたい機能のモデルだけを導入してください。  
追加モデルなしでも画像生成ができます。

追加モデルを配置した後はGUIを再起動してください。

## 開発者向け

ソースからビルドする場合は、以下が必要です。

- Visual Studio 2022（C++ Desktop Development）
- CMake、Git、PowerShell、curl、tar

以下の順に実行します。

1. `build-win.bat`：CPU推論エンジンをビルドし、`sd-cli.exe` を生成します。
2. `build-gui.bat`：Windows向けGUIをビルドし、`anima-gui.exe` を生成します。

生成されたexeはプロジェクトルートに配置されます。  
GUIのビルド時にwxWidgets 3.2.12を取得し、SHA-256を確認します。

`engine/` にはビルド用のソースを収録しています。

`package-win.bat` を実行すると、配布ZIPを `dist/` に作成します。

詳細資料：

- [GUI](gui/README.md)
- [AVX2高速化](docs/fork-avx2-windows.md)
- [SnapRef v3](docs/snapref-modes-windows.md)
- [SnapRef Mix](docs/snapref-mix-windows.md)
- [LLLite](docs/lllite-windows.md)

## ライセンス・帰属表示

本プロジェクトのソフトウェアおよびモデルは無保証です。

コードはMIT Licenseを基本とします。  
移植したSnapRef・LLLiteのコードやwxWidgets等には、各コンポーネントのライセンスが適用されます。

詳細は [LICENSE](LICENSE)、[NOTICE.md](NOTICE.md)、`licenses/` を参照してください。  
元ソースのリビジョンは `SOURCE-REVISIONS.txt` に記載しています。
