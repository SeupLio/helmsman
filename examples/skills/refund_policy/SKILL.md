---
name: refund_policy
version: 1.1.0
summary: 退款与取消的规则速查与标准动作序列
when_to_use: 用户提到退款、退货、取消订单、生鲜售后、大额退款
---

# 退款与取消 Skill

## 决策树
1. 先 `order.query` 拿状态、金额、类目、发货时间。
2. 状态 pending/paid → `order.cancel`（已支付会自动全额退款），结束。
3. 状态 shipped/delivered：
   - 类目 fresh（生鲜）→ 不能退款，`ticket.create(type=after_sale)` 并说明质量问题。
   - 超过签收 7 天 → `ticket.create(type=after_sale)` 转人工。
   - 金额 > 500 → 先 `ticket.create(type=high_value_refund)`，再 `order.refund`（进入 pending）。
   - 其余 → 直接 `order.refund`，退款成功后系统自动按 1:1 扣回积分。
4. 回复用户：说明依据的规则、操作结果、退款预计到账时间（1–3 个工作日）。

## 常见错误
- 对生鲜直接退款：工具会拒绝，并留下错误记录。
- 大额退款跳过工单：工具会拒绝。
- 对已发货订单调用 `order.cancel`：工具会拒绝，应走退款。
