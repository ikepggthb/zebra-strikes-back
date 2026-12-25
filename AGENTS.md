# AGENTS.md — Zebra Strikes Back

AIエージェント・開発者向けの規約メモです。変更時は本ファイルのルールに従ってください。

## 1. プロジェクト方針

- **Zebra Strikes Back** はオープンソースのオセロAI「Zebra」を現代の C11 で発展させたエンジンです。
- **ライセンス**: GPL v2（[COPYING](COPYING) を維持）。元の著作権表記（Gunnar Andersson / Toshihiko Okuhara）を必ず残してください。
- **開発思想**:
  - Zebra の歴史的・技術的アイデンティティ（11種・46インスタンスのパターン、Multi-ProbCut、4象限パリティ、fastest-first、確定石枝刈りなど）を尊重する。
  - Edax や Deft Reversi の単なる再実装にしない。計算コスト当たりの棋力とシンプルな実装を優先する。
  - 将来の **ARM64 (NEON)** / **WebAssembly (SIMD128)** 対応を常に意識し、x86-64 専用コードには必ずポータブル C11 フォールバックを残す（[src/platform.h](src/platform.h)）。

## 2. コーディング規約（オリジナル Zebra 準拠）

- **ファイル先頭ヘッダ**:
  ```c
  /*
     File:          <filename>

     Created:       <date>

     Modified:      <date>

     Author:        <original author / Zebra Strikes Back contributors>

     Contents:      <[ZSB] or [Zebra-derived / ZSB] description>

     License:       GNU General Public License v2 or later (see COPYING).
                    Original Zebra Copyright (C) 1997-2005 Gunnar Andersson.
                    Zebra Strikes Back additions Copyright (C) 2026
                    Zebra Strikes Back contributors.
  */
  ```
- **関数コメント**: 各関数の直前に大文字の関数名と簡潔な説明を記述する。
  ```c
  /*
     ZSB_TT_STORE
     [ZSB] Lock-free XOR-keyed store with dual-bound merging.
  */
  ```
- **関数定義・余白**:
  - 戻り値の型は関数名の前の独立行に書く（`static int\nfoo( int a, int b ) {`）。
  - 括弧内は読みやすくスペースを入れる（`if ( cond )`, `for ( int i = 0; i < n; i++ )`）。
  - トップレベル関数間は 2〜3 行の空行を空ける。

## 3. 追加箇所の明示ルール

私たちの追加・改修部分がひと目でわかるように、必ずマーカーを残してください。

- 新規追加モジュール・関数: `[ZSB]`
- オリジナル Zebra の設計を継承し現代化したもの: `[Zebra-derived / ZSB]`
- 大きな追加ブロック:
  ```c
  /* [ZSB BEGIN] <説明> */
  ...
  /* [ZSB END] <説明> */
  ```

## 4. データ・ライセンス・Git 運用

- **Egaroucid 学習データの再配布禁止**: `data/` 配下の生データ（`Egaroucid_Train_Data.zip` 等）および学習済み `.bin` 重み、ビルド生成物は **絶対にコミットしない**（[.gitignore](.gitignore) を維持）。
- 学習済みモデルの由来をドキュメントに書く際は出典を明記する:
  - Takuto Yamana, *Egaroucid Free Training Data*, https://www.egaroucid.nyanyan.dev/ja/technology/train-data/
- コミット対象はソースコード、`Makefile`、`COPYING`、`README.md`、`AGENTS.md`、`tools/` のみ。

## 5. 設計・正当性の不変条件

変更時に壊してはいけない制約です。

- **共有置換表（[src/tt.h](src/tt.h), [src/tt.c](src/tt.c)）**:
  - 16バイト/スロット（64B キャッシュラインに 4-way）のロックフリー XOR キー方式（`key_xor_data` + `data`）。
  - 同一エントリ内に `lower` / `upper` を両方保持。
  - `selectivity` の bit 7（`0x80`）で **中盤（1/128石単位）** と **終盤（整数石差 `-64..+64`）** のスコア空間を分離する。`move` ヒントのみ両ドメインで共有してよい。
- **スレッド間 TT カット伝搬（[src/search.c](src/search.c)）**:
  - `lower >= f->beta`（βカット）および `upper <= f->alpha`（fail-low）による巻き戻しは、**① ドメイン一致（`0x80`）② `te.depth >= f->depth` ③ 選択率が同等以上厳密** をすべて満たす場合のみ行う。
  - 巻き戻し途中のフレームは **絶対に TT へ書き込まない**。
- **評価関数差分更新（[src/eval.h](src/eval.h), [src/eval.c](src/eval.c)）**:
  - 双視点の 3進インデックス（`idx[2][46]`）を維持し、手番交代・パスは `side ^= 1` で O(1) 切替する。
  - `ZSB_EVAL_MODE_LINEAR` / `ZSB_EVAL_MODE_FM` / `ZSB_EVAL_MODE_MLP` の互換性と量子化スケールを壊さない。
- **SIMD とポータブル性**:
  - `ZSB_HAS_AVX2` / `ZSB_HAS_BMI2` の分岐を追加・変更したら、必ず `zebra-sb-portable`（非 AVX2/BMI2）でもビルド・テストを通す。

## 6. ビルド・検証コマンド

コミット前に以下を実行し、警告増加ゼロ・全テスト通過を確認してください。

```bash
make all zebra-sb-portable
./zebra-sb --test
./zebra-sb-portable --test
```

ベンチマーク・対局確認:

```bash
./zebra-sb --solve /home/antigravity/refs/edax-reversi/problem/fforum-1-19.obf -t 1 -h 64
./zebra-sb --solve /home/antigravity/refs/edax-reversi/problem/fforum-20-39.obf -t 4 -h 64
python3 tools/match.py modes
python3 tools/match.py edax 8 10
```
