# 实验维护说明

## 定位

复核英文问答清晰度分类以及 QNLI 训练数据用量对答案识别的影响。

## 接手先读

先读 README.md 中的指标口径，再读 lab01-qa-evasion-detection/src/transfer.py 的覆盖率定义和 lab02-qa-transfer/src/efficiency.py 的抽样逻辑。

## 目录布局

- lab01-qa-evasion-detection/ 保存原始对照、映射配置和迁移结果。
- lab02-qa-transfer/ 保存分层抽样脚本、逐条预测和汇总结果。

## 构建与测试

在根目录执行 `python3 lab02-qa-transfer/src/verify.py`。重训与依赖安装命令见 README.md。

## 提交与红线

提交遵循 Conventional Commits。保留数据版本和校验值，变动划分或特征时同步更新验证记录。禁止提交原始文本、模型缓存、凭据与个人信息。
