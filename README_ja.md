# Tagger for Stable Diffusion WebUI Forge Neo

[Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) 上で、1枚の画像またはフォルダ内の画像全体から booru 形式のタグを抽出する拡張機能です。

[English README](README.md) | [オリジナル版の README](https://github.com/picobyte/stable-diffusion-webui-wd14-tagger)

WD14 Tagger 拡張機能 [picobyte/stable-diffusion-webui-wd14-tagger](https://github.com/picobyte/stable-diffusion-webui-wd14-tagger) のフォークです。オリジナル版は Forge Neo では読み込めなくなったため、Neo で動くようにした上で整理しました。扱うモデルの大半が WD14 ではなくなったので、ここでは Tagger と呼びます（リポジトリ名は元のままです）。変更点は[オリジナル版との違い](#オリジナル版との違い)にまとめています。開発と動作確認は Forge Neo のみ（neo 2.33.1、Python 3.13）で行っています。Automatic1111 版 WebUI や元の Forge 向けではないので、そちらではオリジナル版を使ってください。

## インストール

1. WebUI の *Extensions* -> *Install from URL* を開き、このリポジトリの URL を入力して *Install* を押します。
   ```
   https://github.com/UkyoMatsushima0607/stable-diffusion-webui-wd14-tagger-neo
   ```
   または `extensions` フォルダに直接クローンします。
   ```sh
   git clone https://github.com/UkyoMatsushima0607/stable-diffusion-webui-wd14-tagger-neo.git extensions/stable-diffusion-webui-wd14-tagger-neo
   ```
2. WebUI を完全に再起動します。*Tagger* タブが追加されます。

オリジナル版を入れている場合は削除して構いません（Forge Neo では読み込めません）。残したままでも支障はありません。このフォークはフォルダ、Python パッケージ、タブ、JavaScript に独自の名前を使っています。

モデルは同梱していません。あるモデルで初めて解析するときに HuggingFace からダウンロードします。大きいモデルは 1GB を超えます。

## 使い方

### 画像1枚

*Single process* タブの *Source* に画像をドロップすると、すぐに解析します。設定を変えたあとは *Interrogate image* を押すと再解析します。同じ画像の再解析ではモデルを動かし直しません。

結果は右側に表示されます。

- **Tags**: タグの文字列です。コピーボタンが付いています。内容は編集でき、*Send to txt2img* と *Send to img2img* はこの欄の内容を送ります。
- その下に、同じタグのリンクと、レーティングとタグの信頼度が並びます。
- **Excluded tags**: 採用されなかったタグと、その信頼度です。

タグのリンクをクリックすると、採用されたタグなら *Keep tag* に、除外されたタグなら *Exclude tag* に追加します。信頼度の一覧では、名前をクリックすると *Keep tag* に、パーセント表示をクリックすると *Exclude tag* に追加します。

### フォルダ内の画像をまとめて

*Batch from directory* タブでフォルダを入力して *Interrogate* を押します。サブフォルダも対象にするには `D:\images\**\*` のような glob パターンを使います。

*Save to tags files* にチェックがあると、画像ごとにタグを書いた `.txt` ファイルを作ります。保存先は画像と同じ場所か、*Output directory* を入力していればその下です。画面に出る結果は全画像の平均です。重複とみられる画像は *Gallery* タブに並びます。

*When the tags file exists* で、すでにタグファイルがある画像の扱いを選びます。

- **Overwrite**: ファイルを書き直します。
- **Skip the image**: その画像を対象から外します。解析せず、画面の結果にも含めません。中断したところから続けるときや、手で直したファイルを残したいときに使います。
- **Append new tags**: ファイルの内容はそのまま残し、まだ入っていないタグだけを末尾に加えます。

進捗は情報欄の上に表示されます。*Interrupt* を押すと処理中の画像を終えたところで止まり、そこまでに済んだ画像のタグファイルは書き出されます。

タブを開いている間は、あるモデルで解析済みの画像をそのモデルでもう一度解析することはありません。設定だけを適用し直すので、すぐに終わります。ファイルは内容で見分けるため、名前を変えたりコピーしたりしても同じものとして扱います。*Settings* タブの *Auto load and save JSON database* を有効にすると、この情報を出力先の `db.json` にも保存し、次回以降も使います。

画像の読み込みと縮小は、モデルが動いている間に複数のスレッドで進めます。RTX 4090 で約100万画素の画像200枚を処理したところ、WD EVA02 Large v3 で毎秒14枚から34枚になりました。約100万画素の PNG 画像200枚を、1枚ずつ、`db.json` なしで処理したときの速度は次のとおりです。

| モデル | 毎秒の枚数 |
| --- | --- |
| WD EVA02 Large v3 | 34 |
| PixAI Tagger v0.9 | 33 |
| Camie Tagger v2 | 80 |
| CL Tagger 1.02 | 33 |
| CL Tagger v2.01a | 42 |
| JoyTag | 92 |

WD v3 モデルと WD 系以外の tagger には複数枚をまとめて渡すこともできます（*Settings* タブの *Images the model is given at once*）。ただし効果は小さく、ビデオメモリを多く使います。WD EVA02 Large v3 では、4枚ずつにすると1枚ずつより10%速くなり、使用量は 2 GB から 3 GB に増えました。8枚ずつは4枚ずつより速くならず、4.8 GB を使いました。

### タブ上の設定

すべての設定は *Interrogate* ボタンを押した時点で読み取ります。画面に表示されている値がそのまま使われます。

| 設定 | 内容 |
| --- | --- |
| Interrogator | 使うモデル。一覧は精度の高い順で、ローカルモデルは末尾に並びます。 |
| Weight threshold | タグを採用する信頼度の下限。`1` にすると一般タグを一切出さず、キャラクタータグだけが残ります。 |
| Character tag threshold | キャラクター名のタグ用の下限。キャラクター名は高い信頼度がないと誤りやすいため、別に設定します。作品名（copyright）のタグを区別できるモデルでは、作品名にもこの値を使います。`1` にするとこれらのタグを一切出しません。JoyTag は、どのタグがキャラクターや作品名かを区別しません。 |
| Min tag fraction in batch and interrogations | 複数の画像、または解析を合算したときに、タグがしきい値を超えている必要がある割合。 |
| Combine interrogations | 次の解析結果を置き換えずに合算します。複数のモデルや画像を組み合わせるときに使います。 |
| Unload model after running | 解析のたびにモデルのメモリを解放します。 |
| Character tags first | キャラクタータグをほかのタグより前に並べます。*Tags* 欄とタグファイルの両方に効きます。 |
| Add the rating as a tag | 最も確からしい rating（`general`、`sensitive`、`questionable`、`explicit` のいずれか）を最後のタグとして加えます。*Tags* 欄とタグファイルの両方に効きます。 |
| Additional tags | 常に先頭に追加するタグ。 |
| Keep tag | 信頼度にかかわらず採用するタグ。ただし、モデルがほぼ否定しているタグ（信頼度 0.005 未満。Camie Tagger と CL Tagger では 0.2 未満）は対象外です。通常の文字列です。 |
| Exclude tag | 採用しないタグ。正規表現で、タグ全体に対して大文字小文字を区別せずに照合します。 |
| Search tag / Replace tag | タグの置き換え。n 番目の検索式に一致したタグを n 番目の置換タグにします。検索側は Exclude tag と同じ正規表現です。 |
| Multi string search | 入力した文字列のいずれかを含むタグだけを表示します。*Move visible tags to ...* は表示中のタグを Keep / Exclude に追加します。 |
| Preset | 上記の設定を名前を付けて保存し、あとで読み込みます。 |

### *Settings* タブの設定

*Settings* -> *Tagger* にあります。

| 設定 | 既定値 |
| --- | --- |
| Tag file output format: タグファイルの名前。`[name]`、`[extension]`、`[hash:<アルゴリズム>]`、`[output_extension]` が置き換えられます。 | `[name].[output_extension]` |
| Maximum number of tags to be shown in the UI: 画面に表示するタグの最大数。タグファイルには、しきい値を超えたタグがすべて書かれます。 | 100 |
| Set the thresholds to those of its author when an interrogator is picked: モデルを選んだときに、しきい値を作者の示す値にする | オン |
| Use the threshold a model has for each of its tags, instead of the two thresholds (CL Tagger v2): モデルがタグごとに持っているしきい値を、2つのしきい値の代わりに使う | オン |
| Unload the other models when one is used: あるモデルを使うときに、他のモデルを解放する | オン |
| Images the model is given at once: フォルダの一括解析でモデルに一度に渡す枚数。ローカルモデルには1枚ずつしか受け取れないものもあります。増やすと少し速くなり、ビデオメモリを多く使います。 | 1 |
| Categories of tags that are left out: 除外するタグのカテゴリ（カンマ区切り）。WD tagger よりカテゴリの多い tagger 向けです。 | `artist, meta, year, quality, model` |
| Glob recursively with input directory pattern: 入力パターンを再帰的に展開する | オン |
| Auto load and save JSON database: 一括解析の信頼度を出力先の `db.json` に保存し、次回はモデルを動かさずに済ませる。変更のない画像はファイルを読むこともしません | オフ |
| Write weights to tags files: タグファイルに重みも書く | オフ |
| Console log tag counts per file, no progress bar: ファイルごとのタグ数をコンソールに出す（進捗バーなし） | オフ |
| Use spaces instead of underscore: アンダースコアを空白にする | オン |
| Underscore replacement excludes: 空白にしないタグ（`^_^` などの顔文字） | |
| Escape brackets: 括弧をエスケープする | オフ |
| HuggingFace cache directory: モデルの保存先 | 下記参照 |

## モデル

| UI 上の名前 | API での名前 | 提供元 |
| --- | --- | --- |
| WD EVA02 Large v3（既定） | `wd-eva02-large-tagger-v3` | [SmilingWolf](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3) |
| WD ViT Large v3 | `wd-vit-large-tagger-v3` | [SmilingWolf](https://huggingface.co/SmilingWolf/wd-vit-large-tagger-v3) |
| WD SwinV2 v3 | `wd-swinv2-tagger-v3` | [SmilingWolf](https://huggingface.co/SmilingWolf/wd-swinv2-tagger-v3) |
| PixAI Tagger v0.9 | `pixai-tagger-v0.9` | [PixAI](https://huggingface.co/pixai-labs/pixai-tagger-v0.9)、ONNX 版は [deepghs](https://huggingface.co/deepghs/pixai-tagger-v0.9-onnx) |
| Camie Tagger v2 | `camie-tagger-v2` | [Camais03](https://huggingface.co/Camais03/camie-tagger-v2) |
| CL Tagger 1.02 | `cl-tagger-1.02` | [cella110n](https://huggingface.co/cella110n/cl_tagger) |
| CL Tagger v2.01a | `cl-tagger-v2` | [cella110n](https://huggingface.co/cella110n/cl_tagger_v2)（リンク先でライセンスへの同意が必要） |
| JoyTag | `joytag` | [fancyfeast](https://huggingface.co/fancyfeast/joytag) |

ダウンロードしたモデルは HuggingFace のキャッシュフォルダに保存されます。環境変数 `HF_HOME` を自分で設定していない限り、Forge Neo はこれを WebUI の `models/diffusers` にします。設定で変更できます。

### WD 系以外の tagger

最後の5つは WD tagger ではなく、扱えるタグも想定されているしきい値も異なります。モデルを選ぶと、タブのしきい値が作者の示す値に変わります（WD tagger は 0.35 と 0.85）。*Settings* タブの *Set the thresholds to those of its author when an interrogator is picked* で無効にできます。プリセットは保存時のしきい値をそのまま読み込みます。

| モデル | タグ | 作者が示すしきい値 | ダウンロード | ライセンス |
| --- | --- | --- | --- | --- |
| PixAI Tagger v0.9 | 13461個: 一般タグとキャラクター3720個。レーティングなし。 | 0.3、キャラクターは 0.85 | 1.3 GB | Apache 2.0 |
| Camie Tagger v2 | 70527個: 一般、キャラクター26968個、作品、作者、メタ、年、レーティング | タグを多めにするなら 0.49、誤りを減らすなら 0.61 | 0.8 GB | GPL 3.0 |
| CL Tagger 1.02 | 51213個: 一般、キャラクター20588個、作品、作者、メタ、品質、モデル、レーティング | 0.55、キャラクターは 0.6 | 1.4 GB | Apache 2.0 |
| CL Tagger v2.01a | 108139個: 一般、キャラクター49652個、作品、メタ、品質、レーティング | 0.5 | 2.2 GB | 独自（下記参照） |
| JoyTag | 5813個、カテゴリの区別なし（少数含まれるキャラクター名や作品名も通常のタグ扱い）。レーティングなし。 | 0.4 | 0.4 GB | Apache 2.0 |

- WD tagger にないカテゴリのうち、作品名（copyright）は他のタグと一緒に出力しますが、キャラクター用のしきい値を超える必要があります。作品名もキャラクター名と同じく固有名で、誤ったときの害が同じくらい大きいためです。作者、メタ、年、品質、モデルは、キャプションには不要なことが多いので除外します。*Settings* タブの *Categories of tags that are left out* で変更できます。
- レーティングのないモデルでは *Add the rating as a tag* を有効にしても何も追加されません。キャラクターのないモデルでは、キャラクター用のしきい値と *Character tags first* は効きません。
- Camie Tagger と CL Tagger は、どんな画像でも、扱えるタグのほぼすべてに 0.05〜0.1 程度の信頼度を返します。これらのモデルでは 0.2 以上のタグだけを残すので、しきい値を 0.2 より下げても 0.2 のときよりタグは増えません。API は従来どおり全タグを返します。
- **CL Tagger v2 はタグごとにしきい値を持っています**。学習時に最も成績の良かった値で、多くのタグで 0.53 前後、全体では 0.12〜0.72 です。作者のデモはこれを既定で使っており、この拡張機能も同じです。タグは自分のしきい値（ただし 0.3 を下限とする）を超えたときに採用し、モデルがほとんど当てられない 118 個のタグは出しません。このときタブの2つのしきい値は効きませんが、`1` にすれば一般タグまたはキャラクタータグを出さなくなる点は同じです。検証用の画像では、0.5 で 47 個だったタグが 42 個になりました。`solo`（信頼度 0.57、必要な値は 0.63）や `twintails` が消え、`fingernails`（0.48）が加わっています。*Settings* タブの *Use the threshold a model has for each of its tags* で無効にできます。ローカルモデルでは、タグのファイルと同じフォルダにある `...tag_metrics.npz` を使います。他のモデルにはタグごとのしきい値は付いていません。PixAI Tagger にあるのは、選んだときに設定される2つの値だけです。
- モデルは初めて使うときにダウンロードされ、この拡張機能には含まれません。ライセンスは各作者のものが適用されます。
- **CL Tagger v2** は[独自のライセンス](https://huggingface.co/cella110n/cl_tagger_v2/blob/main/LICENSE.md)（モデルの再配布の禁止など）で公開されており、同意した人だけが取得できます。HuggingFace にログインしてモデルのページでアクセスを申請し、アカウントのトークンをこのパソコンに設定してください（`hf auth login` を実行するか、環境変数 `HF_TOKEN` を設定）。済んでいない場合は、モデルを使おうとしたときにその旨が表示されます。作者は `v2_01a` を暫定版としており、同じ名前のまま内容が差し替えられることがあります。

### ローカルモデル

ダウンロードせずに使いたいモデルや、一覧にないモデルは、`models/TaggerOnnx` にフォルダを作り、`.onnx` ファイル1つと、そのタグ一覧のファイルを置きます。

```
models/
└╴TaggerOnnx/
  └╴my-tagger/
    ├╴model.onnx
    └╴selected_tags.csv
```

フォルダ名がモデル名になります。モデルの種類は、タグ一覧のファイルから判断します。

| タグ一覧のファイル | 判定される種類 |
| --- | --- |
| `.csv`（複数あれば `selected_tags.csv`） | WD tagger |
| `ips` 列のある `.csv` | PixAI Tagger |
| `...metadata.json` | Camie Tagger |
| `tag_mapping.json` | CL Tagger 1 |
| `...vocabulary.json` | CL Tagger v2 |
| `top_tags.txt` | JoyTag |

画像の前処理はその種類のモデルに合わせるので、別のモデルは同じ作り方のものでないと正しく動きません。CL Tagger v2 の `model.onnx.data` のように、モデルに付属するファイルがある場合は同じフォルダに置いてください。

フォルダ名を上の表の API 名（例: `wd-swinv2-tagger-v3`）にすると、そのモデルのダウンロードの代わりに使われます。別の場所に置く場合は起動オプション `--onnxtagger-path` で指定します。追加したら *Interrogator* の横の更新ボタンを押してください。

## GPU で動かす

GPU 版の onnxruntime が入っていない限り CPU で動きます。インストーラーが入れるのは CPU 版だけです。どの GPU 版が動くかは PyTorch の CUDA によって決まるためです（後述）。NVIDIA の GPU があるのに使われていない場合は、最初にモデルを読み込むときに、下の2つのコマンドをその環境のパスに合わせてコンソールに表示します。CPU でも1枚なら少し待つ程度ですが、大量の画像を一括解析するなら GPU が有利です。

切り替えるには、WebUI を終了してから、WebUI の Python 環境でパッケージを入れ替えます。

```sh
venv\Scripts\python.exe -m pip uninstall -y onnxruntime
venv\Scripts\python.exe -m pip install onnxruntime-gpu
```

モデルを読み込むと、コンソールに実行先が `(CUDA)` または `(CPU)` と表示されます。元に戻すには `onnxruntime-gpu` を削除して `onnxruntime` を入れ直します。

`onnxruntime-gpu` には CUDA と cuDNN が含まれておらず、PyTorch に同梱されているものを使います。そのため、WebUI の PyTorch と同じ CUDA 向けにビルドされたバージョンが必要です。`onnxruntime-gpu` 1.32 は CUDA 13 と cuDNN 9 向けで、PyTorch `cu130` の同梱物と一致します。合わない場合は、コンソールにその旨を表示して CPU で動きます。

`onnxruntime-gpu` 1.32.0、PyTorch 2.14 `cu130`、RTX 4090 での実測値です（1枚あたり、画像の読み込み時間を除く）。

| モデル | CPU | GPU | 読み込み中のビデオメモリ |
| --- | --- | --- | --- |
| WD EVA02 Large v3 | 0.83 秒 | 0.026 秒 | 約 2.1 GB |

信頼度は CPU と GPU でわずかに異なります（この計測では 0.004 未満）。しきい値ちょうど付近のタグは結果が変わることがあります。新しい NVIDIA の GPU は、指定しない限り桁数を減らした計算（TF32）を行うためで、その分 2〜7 割ほど速くなります。影響が大きかったのは JoyTag だけ（最大 0.04）なので、JoyTag では TF32 を切っています。速度は 2 割ほど落ちますが（1枚 6.7 ms が 8.2 ms）、GPU と CPU の結果が一致します（差 0.0001）。

注意点:

- 読み込んだモデルは *Unload all interrogate models* を押すまでビデオメモリ（1.5〜3.5 GB）を保持し、WebUI がチェックポイントを読み込むときの計算には入りません。ビデオメモリに余裕がない場合は *Unload model after running* にチェックを入れてください。
- 別のモデルで解析すると、それまで読み込まれていたモデルを先に解放するので、読み込まれているモデルは常に1つです。多数の画像でモデルを比較するときなど、読み込み直しを避けたい場合は、*Settings* タブの *Unload the other models when one is used* をオフにしてください（検証では4モデルで 6.4 GB を使いました）。API は自動では解放しません。
- `onnxruntime` と `onnxruntime-gpu` はどちらか一方だけを入れてください。他のパッケージ（insightface など）が `onnxruntime` に依存しているため、`pip` がそれを不足として報告したり、後でそうしたパッケージを入れたときに `onnxruntime-gpu` と並べて入れてしまうことがあります。その場合は両方を削除してから `onnxruntime-gpu` を入れ直してください。

`--additional-device-ids gpu:1` で別の GPU を選べます。`--additional-device-ids cpu:0` を付けると常に CPU で動かします。

## API

WebUI を `--api` 付きで起動します。`--api-auth` を使っている場合は、ここでも同じ認証が必要です。

| エンドポイント | |
| --- | --- |
| `GET /tagger/v1/interrogators` | モデル名の一覧。 |
| `POST /tagger/v1/interrogate` | 画像1枚を解析します。 |
| `POST /tagger/v1/unload-interrogators` | 読み込み済みの全モデルのメモリを解放します。 |

`interrogate` のリクエスト:

```json
{
  "image": "<画像ファイルを base64 エンコードしたもの>",
  "model": "wd-vit-tagger-v3",
  "threshold": 0.35,
  "character_threshold": 0.85
}
```

`threshold` を省略すると `0` になり、すべてのタグを返します。`character_threshold` を省略すると `threshold` と同じ値になります。レスポンスは、しきい値を超えたタグの信頼度と、すべてのレーティングの信頼度です。

```json
{
  "caption": {
    "tag": {"1girl": 0.99, "solo": 0.97},
    "rating": {"general": 0.92, "sensitive": 0.07, "questionable": 0.0, "explicit": 0.0}
  }
}
```

API が返すタグはモデルの表記そのまま（`long_hair`）です。アンダースコアの置換や Keep / Exclude など、タブ上の設定は適用されません。

## オリジナル版との違い

Forge Neo で動かすための変更:

- Forge Neo、Gradio 4、Pydantic 2 で削除・改名されたものへの対応。
- アップロードした画像の解析が2回ではなく1回になりました。
- タグのクリックが再び動くようになりました。引用符や括弧を含むタグでも動きます。

削除したもの:

- **DeepDanbooru モデル**と、TensorFlow が必要だった機能すべて。*huge batch query* モードと起動オプション `--deepdanbooru-projects-path` も含みます。対応するのは ONNX モデルだけになり、TensorFlow をインストールしなくなりました。
- **API のキュー機能**（`queue` と `name_in_queue`）。解析は1リクエストに1レスポンスです。
- WD14 v1 と v2 のモデル、ML-Danbooru のモデル、WD v3 のうち小さい2つ（ConvNeXT と ViT）。残したモデルのほうが精度が高いためです。WD 形式のモデルは[ローカルモデル](#ローカルモデル)として引き続き使えます。
- オリジナル版の `shell_scripts` フォルダとコントリビューションガイド。
- 設定項目 *Store images in database*。

動作が変わったもの:

- API でのモデル名が HuggingFace のリポジトリ名になりました。例えば `wd-swinv2-tagger-v3` です。
- 既定のモデルは一覧の最後ではなく WD EVA02 Large v3 です。
- キャラクタータグに専用のしきい値があり、作品名のタグにも使います。
- タブ上の設定は解析する時点で読み取ります。オリジナル版は入力欄を離れるたびにサーバーへ送る作りで、画面の表示とずれることがあり、画像生成中は終わるまで待たされました。
- *Multi string search* は正規表現ではなく、入力した文字列そのものを探します。
- *Maximum number of tags to be shown in the UI* は画面表示だけの上限になりました。オリジナル版ではタグファイルのタグもこの数（既定 100）までに切られていました。
- モデルを選ぶと、しきい値が作者の示す値に変わります。
- あるモデルを使うと、他のモデルを解放します。
- 名称を Tagger にしました（README とコンソールの表示）。
- JSON データベース（`db.json`）は既定でオフです。形式も独自のものになりました。画像ごとにファイルのサイズ・更新日時・チェックサムを、チェックサムごとに各モデルの信頼度を記録します。オリジナル版の `db.json` は読み込まず、置き換えます。
- 信頼度 0.005 未満（Camie Tagger と CL Tagger では 0.2 未満）のタグは最初に捨てます。もともと表示されないタグですが、以前は *Keep tag* で採用できました。
- *Combine interrogations* は、チェックを入れてからの解析をすべて合算します。オリジナル版で合算されるのは、キャッシュから読んだ結果だけでした。
- `models/TaggerOnnx` 内のフォルダは、名前を問わずローカルモデルとして扱います。

追加したもの:

- WD v3 モデル、PixAI Tagger v0.9、Camie Tagger v2、CL Tagger 1.02 と v2.01a、JoyTag。
- コピーボタン付きの *Tags* 欄。
- API の `character_threshold`。
- CL Tagger v2 がタグごとに持っているしきい値。
- NVIDIA の GPU があるのに onnxruntime が使えないときの、コンソールの案内。
- フォルダの一括解析で画像を複数スレッドで読み込み、2〜4倍速くなりました。
- フォルダの一括解析の進捗表示と *Interrupt* ボタン。
- *When the tags file exists*: 既存のタグファイルを上書きする、画像をスキップする、追記する、から選べます。
- 解析結果をブラウザのセッションごとに持ちます。オリジナル版は全体で1つを共有していたため、2つのタブや2人の利用者が互いの結果を見たり書き換えたりしていました。
- ローカルモデルとして、WD tagger 以外の、一覧にある種類のモデルも使えます。
- pandas と OpenCV が不要になりました。WD tagger 用の画像の縮小は、モデルの作者のデモと同じく Pillow で行います。そのため信頼度がわずかに変わります（検証では最大 0.04）。モデルの入力より小さい画像は拡大するようになりました。以前は白い正方形の中央に置いていたため、タグの精度が落ちていました。
- WebUI なしで動くテスト: `python -m unittest discover -s tests -t .`
- *Character tags first* と *Add the rating as a tag*。

## クレジット

- オリジナルの拡張機能は [toriato](https://github.com/toriato/stable-diffusion-webui-wd14-tagger) によるもので、このフォークの元になったフォークは [picobyte](https://github.com/picobyte/stable-diffusion-webui-wd14-tagger) がメンテナンスしていました。
- WD tagger モデルは [SmilingWolf](https://huggingface.co/SmilingWolf) によるもので、画像の前処理はそのモデルのデモから取り入れています。
- PixAI Tagger は [PixAI](https://huggingface.co/pixai-labs/pixai-tagger-v0.9)、Camie Tagger は [Camais03](https://huggingface.co/Camais03/camie-tagger-v2)、CL Tagger は [cella110n](https://huggingface.co/cella110n)、JoyTag は [fancyfeast](https://huggingface.co/fancyfeast/joytag) によるものです。画像の前処理は各作者のコードに合わせています。

オリジナル版は著作権について「パブリックドメイン（`dbimutils.py` などの借用部分を除く）」と記載しています。
