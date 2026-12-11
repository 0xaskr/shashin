# 交接说明（2026-12-11）

本文件记录一次真实照片库整理的工作状态，供下一个会话接手。仓库是公开的，所以库路径、
coser 名和目录名一律不写；这些只在本地 `~/.config/shashin/shashin.toml` 和
`~/.config/shashin/private_patterns.txt` 里。

## 1. 状态

- 全部模块已实现并有测试：`dev/check.sh` 通过，`dev/privacy_check.sh` 通过。
- 真实库（约 66,000 个文件）**从未被修改**，方案只做模拟。
- 嵌入：三套完整嵌入（`dinov2`、`embeddinggemma2`、`siglip`），各 34,767 张，同一套文件行。
- 聚类：采用 `final3`。
  - EmbeddingGemma 2 + `--owner-must-link`，knn 20，min_similarity 0.88，resolution 4，
    owner_join_min_similarity 0.955。
  - 效果：B-cubed P/R/F1 **.998/.787/.880**，ARI .795，未归类 2.16%，共 1,029 组。
  - 用户已整理的目录被当作真值：散落的同图副本 **98.97%** 归到其伙伴所在目录，
    没有一张被送进错的目录。
- 剩余部分由 `shashin resolve` 用脚本证据判定（名字、拍摄时间、尺寸、嵌入）。
  - 规则按"真正所属目录不在候选里"的情况一起校准，只有校准准确率 ≥95% 的规则才自动合并。
  - 实测：拍摄时间规则 100%（89/89），嵌入规则 91.5%（-> 需确认），名字规则 73-74%（-> 留在原处）。
- 方案 `plan/r5`：**11 项不变量全部通过**，885 个动作 / 54,525 次操作，
  其中自动 575、需确认 310；隔离 6,560 个文件 / 31.3 GiB；合并 595 套；
  新建 67 个目录；重新编号 660 个目录；复核事项 797 条。

## 2. 模块和写法

流水线：catalog/tiers → embed → index(kNN) → cluster(+affinity, owner must-link) →
photos(同图核验、选最佳版本) → video/order/naming/audit → decide → plan builder →
simulate/review（11 条不变量）→ apply（默认 dry-run，需复核报告哈希与确认清单）→ undo。

方案按批次分 13 类：ad-quarantine、dup-exact、dup-video、version-merge、format-fix、
archive-quarantine、order-fix、set-split、set-merge、set-new、relocate、cleanup、name-fix。

关键约束（都由测试锁住）：

- 排除目录永不读、永不碰。
- 目标优先级：用户目录 > 下载目录 > 新建目录（新建用 ASCII 名）。
- 每个"照片"保留最佳版本；字节相同的副本进隔离区；被隔离的副本若带用户标签而保留版本没有，
  要出复核项。
- 合并一套时来源不留残余；有残余必须列出来。
- 编号 `NNN_`，系列不能交错；排序门槛判 `ok` 的目录保持原有浏览顺序。
- 不加冲突后缀；冲突按执行后的状态检查。
- 同一角色的不同服装是两套。
- 加密压缩包不碰；digiKam 标签不作为选版本依据。

## 3. 未完成

代码层面（详见本地复核报告）：

1. resolve 的目标只接受已存在、未排除的用户目录（或放在用户目录下的下载目录）。
   指向合集/下载目录或不存在的目录时改为复核项，来源留在原处；补篡改测试。
2. 一个动作的确定程度取它所有来源里最严格的那个：某一份来源是自动，
   不能把整套动作都变成自动。
3. 排序门槛判 `ok` 的目录严格保持浏览顺序；只有判 `fix` 且有真实拍摄时间佐证的目录，
   以及没有编号的散图，才按时间排。
4. `review_items.json` 目前只存前 200 条，要改成全部写出。
5. `plan_meta` 记录 resolve/pair 文件对应的聚类名与时间戳。

流程层面：

1. 修完后重新生成方案，要求 11 项不变量全部通过。
2. 抽查：合并、新建目录、选版本各抽 30 条看缩略图拼图；视频改名单独看。
3. 生成给用户的需确认清单和复核清单，再写报告，数字取自最终方案的
   `summary.json` 和 `review_report.json`。

## 4. 环境

- 项目在 WSL 的 `~/projects/shashin`；开发在同步的工作副本里，用 `dev/sync.sh`
  （`SHASHIN_WC`、`SHASHIN_REPO` 两个环境变量）推过去。
- Python 3.14 venv 在 `~/shashin-env/venv`，torch 2.15 + CUDA 13.2，单卡 12 GB。
  模型在 `~/shashin-env/models`，派生数据在 `~/shashin-work`。
- 嵌入增量运行：中断后重跑只补缺的行（`embed/runner.py` 的 `.partial` 目录 + `failed.json`）。
  读取嵌入请用 `embed.runner.load_complete()`，它会拒绝未完成或有待续跑的集。
- 常用命令
  - 目录与分层：`shashin catalog`、`shashin tiers`
  - 嵌入：`shashin embed --backend embeddinggemma2 --name embeddinggemma2`
  - 聚类：`shashin cluster --embeddings embeddinggemma2 --algo graph --name final3 --owner-must-link ...`
  - 评估：`shashin evaluate --clustering final3 --holdout 0.2`
  - 剩余部分判定：`shashin resolve --clustering final3 --embeddings embeddinggemma2`
  - 方案：`shashin plan --clustering final3 --affinity <dir> --resolve <file> --out <dir>`
  - 复核与模拟：`shashin review <plan>`、`shashin apply <plan>`（默认 dry-run）
- 隐私：`dev/privacy_check.sh` 用仓库外的固定字符串列表扫描全部文件和文件名，
  仓库里的任何文本都不能出现真实名字或路径。

## 5. 备份

完整备份（仓库历史、工作副本、派生数据、模型、venv 包清单）在 D 盘，
含 `SHA256SUMS.txt`。venv 本身不备份，按 `venv-freeze.txt` 重建。
