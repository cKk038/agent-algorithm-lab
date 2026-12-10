import json
from typing import Literal
from loguru import logger
from pydantic import BaseModel, Field, ValidationError, model_validator


class GameAction(BaseModel):
    """定义实时游戏 Agent 的强类型动作输出协议。"""

    # Literal 限制该字段只能取这三个字符串之一
    action_type: Literal["click", "key", "wait"]
    # 坐标范围限定在 [0.0, 1.0] 归一化比例（不依赖具体屏幕分辨率）
    x: float | None = Field(default=None, ge=0.0, le=1.0, description="点击横坐标比例")
    y: float | None = Field(default=None, ge=0.0, le=1.0, description="点击纵坐标比例")
    key: str | None = Field(default=None, description="按键名，如 'space', 'ArrowRight'")
    reason: str = Field(min_length=1, max_length=200, description="一句话决策理由")

    # TODO 1（核心校验器，4~6 行）:
    # 使用 @model_validator(mode="after") 写一个跨字段校验方法 check_required_fields(self)：
    # - 如果 self.action_type == "click"，检查 self.x is None or self.y is None，若是则 raise ValueError("click 动作必须提供 x 和 y 坐标")
    # - 如果 self.action_type == "key"，检查 not self.key，若是则 raise ValueError("key 动作必须提供 key 字段")
    # - 最后必须 return self
    @model_validator(mode="after")
    def check_required_fields(self) -> "GameAction":
        # 你的代码写在这里
        if self.action_type == "click":
            if self.x is None or self.y is None:
                raise ValueError("click 动作必须提供 x 和 y 坐标")
        elif self.action_type == "key":
            if not self.key:
                raise ValueError("key 动作必须提供 key 字段")

        return self


def parse_llm_action(raw_json: str) -> GameAction | None:
    """尝试把 VLM 返回的原始 JSON 字符串解析为合法的 GameAction。"""
    # TODO 2（异常捕获 + loguru 日志，6~8 行）:
    # 1. 在 try 块里调用 GameAction.model_validate_json(raw_json) 得到 action
    # 2. 用 logger.info(...) 打印解析成功的 action，并 return action
    # 3. 捕获 ValidationError as e：用 logger.warning(...) 打印失败原因，并 return None
    # 你的代码写在这里
    try:
        action = GameAction.model_validate_json(raw_json)
        logger.info(f"解析成功：{action}")
        return action
    except ValidationError as e:
        logger.warning(f"非法动作已拦截：{e}")
        return None



def main() -> None:
    # 配置 loguru：同时把日志写入 logs/schema_test.log（自动建目录）
    logger.add("logs/schema_test.log", rotation="5 MB", encoding="utf-8")

    # 1. 打印给 vLLM 受限解码用的 JSON Schema（下周 12-14 直接复用！）
    schema = GameAction.model_json_schema()
    logger.info("生成的 JSON Schema:\n" + json.dumps(schema, indent=2, ensure_ascii=False))

    # 2. 准备 4 条测试样本（2 条合法，2 条非法）
    test_cases = [
        '{"action_type": "click", "x": 0.5, "y": 0.3, "reason": "点击开始按钮"}',
        '{"action_type": "key", "key": "space", "reason": "起跳躲避障碍物"}',
        '{"action_type": "click", "x": 1.5, "y": 0.3, "reason": "坐标越界测试"}',
        '{"action_type": "click", "reason": "故意漏掉 x 和 y 坐标测试跨字段校验"}',
    ]

    # TODO 3（3~4 行）:
    # 遍历 test_cases，逐条调用 parse_llm_action(raw)，统计成功了多少条、拦截了多少条，并用 logger.success(...) 打印汇总结果
    # 你的代码写在这里
    ok_count, false_count = 0, 0
    for raw in test_cases:
        res = parse_llm_action(raw)
        if res is not None:
            ok_count += 1
        else:
            false_count += 1

    logger.success(f"成功了：{ok_count}条，失败了：{false_count}条")



if __name__ == "__main__":
    main()