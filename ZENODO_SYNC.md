# Zenodo 存档 + 获取 DOI 步骤（投稿 Scientific Data 硬门槛）

> 目标：把本仓库（尤其是 `data/` 里的发布数据）在 **Zenodo** 上做长期存档，拿到一个 **正式 DOI**，写进稿件 *Data Records* 和 *Code availability* 节。
> Scientific Data 只要求"长期保存 + 稳定 DOI + 开放许可 + 匿名 HTTPS 下载"，**不指定仓库**。GitHub 单独不够（无 DOI、无长期存档），所以用 **GitHub + Zenodo** 组合：Zenodo 存档你 GitHub 的某个 Release，自动生成 DOI。

---

## ⚠️ 网络切换顺序（你当前网络限制）

你用 WorkBuddy 时**不能登 GitHub**，所以分工如下：

| 阶段 | 网络 | 你做的事 |
|---|---|---|
| 准备 | WorkBuddy 网络 | ✅ 已完成：本文件夹（`Breast-Disease-Text-Dataset-Construction-and-Validation/`）已整理好，含 `data/`、代码、README、build_release.py |
| 上传 | **切换网络**（能登 GitHub） | 建 GitHub 仓库 → `git push` 本文件夹 → 发 Release → 连 Zenodo 拿 DOI |
| 回填 | 任一种网络 | 把 DOI 告诉我，我帮你回填稿件占位符 |

**重要**：Zenodo 存档的是 GitHub **Release 的快照**，所以务必先 `git push` 完整内容（含 `data/`），再发 Release，再连 Zenodo。顺序反了会漏数据。

---

## 步骤 1：在 GitHub 建仓库（切换网络后）

1. 登录 github.com → **New repository**。
2. Repository name 必须填：**`Breast-Disease-Text-Dataset-Construction-and-Validation`**（与稿件里的 URL 一致）。
3. 设为 **Public**（审稿人要能匿名下载）。
4. **不要**勾选 "Add a README / .gitignore / LICENSE"（本地已经有了，避免冲突）。
5. 创建空仓库，记下它的 HTTPS 地址 `https://github.com/GXwangye/Breast-Disease-Text-Dataset-Construction-and-Validation.git`。

## 步骤 2：把本文件夹推上去

在本文件夹内打开终端（Git Bash / PowerShell）：

```bash
cd Breast-Disease-Text-Dataset-Construction-and-Validation
git init
git add .
git commit -m "Initial release: breast disease consultation text dataset v1.0"
git branch -M main
git remote add origin https://github.com/GXwangye/Breast-Disease-Text-Dataset-Construction-and-Validation.git
git push -u origin main
```

> 推送前确认 `data/` 下的 12 个 CSV 都在（已生成，约 11k–13k 行）。`.gitignore` 不会忽略它们。

## 步骤 3：发一个 GitHub Release

1. 仓库页面 → 右侧 **Releases** → **Draft a new release**。
2. Tag 填：`v1.0`（或 `v1.0.0`）。
3. Release title：`Breast Disease Consultation Text Dataset v1.0`。
4. 描述：粘贴一段简短说明（可用 README 摘要）。
5. 勾选 **Set as the latest release** → **Publish release**。
6. Zenodo 只能抓 **带 Tag 的 Release**，所以这一步必须做。

## 步骤 4：连 Zenodo，自动拿 DOI

1. 打开 https://zenodo.org → 用 **GitHub 账号**登录（或注册后点 **Log in → GitHub**）。
2. 首次使用：进 **GitHub** 设置页（Zenodo 左侧菜单 *GitHub*），**Authorize** Zenodo 读取你的仓库，并在列表里把 `Breast-Disease-Text-Dataset-Construction-and-Validation` 的开关打开。
3. 回到 Zenodo **Upload** 或 **GitHub** 页面，几秒后会出现你刚发的 `v1.0` Release。
4. 点进去 → 填基本元数据（标题、作者 Ye Wang、描述、关键词 *breast disease, medical NLP, LLM annotation, Chinese, dataset*、上传类型 **Dataset**）。
5. **License** 选 **CC-BY 4.0**（数据许可，与 DATA_README 一致）。
6. 点 **Publish** → Zenodo 生成 **DOI**（形如 `10.5281/zenodo.XXXXXXX`）。

## 步骤 5：回填稿件占位符

拿到 DOI 后，把 `10.5281/zenodo.XXXXXXX` 发给我，我会自动回填：

- `DataDescriptor_BreastDiseaseDataset.md` 的 *Data Records* 与 *Code availability* 节 `DOI placeholder`；
- `DATA_README.md` 顶部 `DOI: [Zenodo DOI — assigned at deposition]`；
- 重新生成 `DataDescriptor_BreastDiseaseDataset.docx`；
- README.md 顶部的 `[DOI placeholder]` 与引用链接。

---

## 常见问题

- **Zenodo 找不到我的仓库？** 检查步骤 4 的 GitHub 授权开关是否打开，且 Release **带 Tag**（Zenodo 不抓未打 Tag 的提交）。
- **数据要改怎么办？** 改完 `data/` → `git commit` → 发**新 Release**（如 `v1.1`）→ Zenodo 会生成**新 DOI**（旧 DOI 永久保留，不删）。
- **嫌 Zenodo 慢/卡？** 备选：直接把 `data/` 传 **Figshare**（也发 DOI，且上传更简单），同样满足 SD 要求；只需在稿件里把 Zenodo 换成 Figshare DOI。
- **审稿人要匿名下载**：GitHub 公开库 + Zenodo 公开存档都满足"匿名 HTTPS 下载"，无需额外处理。
