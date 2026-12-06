# DAAMEE_EEGNet_LOSO_valence_DEBUG

- 协议: `{'name': 'loso', 'val_subjects': 3}`  模型: `eegnet`  已完成折数: 2
- 配置: `config.json`(全部超参数),入口脚本副本: `entry_script.py`

## 结果(测试集,取验证精度最佳轮的权重)

| 指标 | 均值 ± 标准差(跨折) |
|---|---|
| Accuracy | 0.7377 ± 0.3362 |
| Macro-F1 | 0.6662 ± 0.4545 |
| Balanced accuracy | 0.7377 ± 0.3362 |
| 多数类基线(猜最多的类) | 0.7500 |
| 合并所有折预测的 Accuracy | 0.7377 |

## 早停 / 拟合诊断

- 早停触发的折: 0 / 2;跑满 max_epochs 仍未触发早停的折: 2(这些折可能训练不足,请把 max_epochs 调大)
- 平均最佳轮次: 1.5;单折总耗时累计 0.01 小时
- 欠拟合嫌疑折①(按训练集 accuracy 相对多数类基线的提升 < 0.4 判定,类别不平衡时偏敏感): 2
- 欠拟合嫌疑折②(按训练集 balanced accuracy < 0.5 + 0.15 判定,更稳健): 2
- 停止时验证精度仍在上升的折(且不是被早停停掉的): 0

判读方法: 看每折 `curves_overview.png`——train(eval) 精度很低且和 val 一起低 = 欠拟合(加容量 / 加轮数 / 调学习率);
train 很高而 val 低 = 过拟合/跨被试差异;val 曲线到最后还在上升且没早停 = 轮数不够。
val loss 上升但 val acc 平稳 = 跨被试常见现象,不一定需要停。

## 数据核对(结果异常时先看这里)

- `dataset.csv`:每条样本一行(被试 / trial / 窗口 / 标签 / 是否使用 / 被丢弃的理由)
- `split_assignment.csv`:一行一个窗口、一列一折,值 `tr` / `va` / `te`;用来确认验证集没有从测试被试里漏出来
## 逐折结果

| fold_name   |   n_train |   n_val |   n_test |   best_epoch |   stop_epoch | stop_reason   |   test_acc |   test_macro_f1 |   majority_baseline |   train_acc_at_best |   val_acc | underfit_suspect   |
|:------------|----------:|--------:|---------:|-------------:|-------------:|:--------------|-----------:|----------------:|--------------------:|--------------------:|----------:|:-------------------|
| loso_sub01  |     12096 |    1344 |      448 |            2 |            3 | max_epochs    |     0.5    |          0.3449 |                 0.5 |              0.6466 |    0.6466 | True               |
| loso_sub02  |     12096 |    1344 |      448 |            1 |            3 | max_epochs    |     0.9754 |          0.9876 |                 1   |              0.6028 |    0.5841 | True               |