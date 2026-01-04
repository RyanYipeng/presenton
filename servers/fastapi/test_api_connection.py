"""
测试自建 API 连通性脚本
URL: http://101.251.216.48/Qwen3-32B/v1
"""

import asyncio
import httpx
from openai import AsyncOpenAI

API_BASE_URL = "http://101.251.216.48/Qwen3-32B/v1"
API_KEY = "null"  # 不需要 key


async def test_basic_connection():
    """测试基本 HTTP 连接"""
    print("=" * 50)
    print("1. 测试基本 HTTP 连接...")
    print("=" * 50)
    
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            # 测试 /models 端点
            response = await client.get(f"{API_BASE_URL}/models")
            print(f"   GET /models 状态码: {response.status_code}")
            if response.status_code == 200:
                data = response.json()
                print(f"   可用模型: {data}")
            else:
                print(f"   响应内容: {response.text[:500]}")
            return response.status_code == 200
    except Exception as e:
        print(f"   ❌ 连接失败: {type(e).__name__}: {e}")
        return False


async def test_chat_completion():
    """测试 Chat Completion API"""
    print("\n" + "=" * 50)
    print("2. 测试 Chat Completion API...")
    print("=" * 50)
    
    try:
        client = AsyncOpenAI(
            base_url=API_BASE_URL,
            api_key=API_KEY,
        )
        
        # 简单的测试请求
        response = await client.chat.completions.create(
            model="Qwen3-32B",  # 根据你的模型名称调整
            messages=[
                {"role": "user", "content": "你好，请回复'连接成功'"}
            ],
            max_tokens=50,
            extra_body={"enable_thinking": False},  # 禁用 thinking 模式
        )
        
        print(f"   ✅ API 响应成功!")
        print(f"   模型: {response.model}")
        print(f"   回复: {response.choices[0].message.content}")
        print(f"   Token 使用: {response.usage}")
        return True
        
    except Exception as e:
        print(f"   ❌ 请求失败: {type(e).__name__}: {e}")
        return False


async def test_structured_output():
    """测试结构化输出（JSON 模式）"""
    print("\n" + "=" * 50)
    print("3. 测试结构化输出 (JSON 模式)...")
    print("=" * 50)
    
    try:
        client = AsyncOpenAI(
            base_url=API_BASE_URL,
            api_key=API_KEY,
        )
        
        # 模拟大纲生成的请求
        response = await client.chat.completions.create(
            model="Qwen3-32B",
            messages=[
                {
                    "role": "system",
                    "content": "你是一个 PPT 大纲生成助手。请以 JSON 格式返回大纲。"
                },
                {
                    "role": "user", 
                    "content": "请为'人工智能简介'生成一个简单的3页PPT大纲，返回JSON格式：{\"slides\": [{\"title\": \"标题\", \"content\": \"内容\"}]}"
                }
            ],
            max_tokens=500,
            extra_body={"enable_thinking": False},
        )
        
        content = response.choices[0].message.content
        print(f"   ✅ API 响应成功!")
        print(f"   回复内容:\n{content}")
        
        # 尝试解析 JSON
        import json
        try:
            # 尝试提取 JSON
            if "```json" in content:
                json_str = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                json_str = content.split("```")[1].split("```")[0]
            else:
                json_str = content
            
            parsed = json.loads(json_str.strip())
            print(f"   ✅ JSON 解析成功: {list(parsed.keys())}")
        except Exception as parse_err:
            print(f"   ⚠️ JSON 解析失败: {parse_err}")
            print(f"   (这可能是正常的，取决于模型输出格式)")
        
        return True
        
    except Exception as e:
        print(f"   ❌ 请求失败: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False


async def test_streaming():
    """测试流式输出"""
    print("\n" + "=" * 50)
    print("4. 测试流式输出...")
    print("=" * 50)
    
    try:
        client = AsyncOpenAI(
            base_url=API_BASE_URL,
            api_key=API_KEY,
        )
        
        stream = await client.chat.completions.create(
            model="Qwen3-32B",
            messages=[
                {"role": "user", "content": "数到5"}
            ],
            max_tokens=50,
            stream=True,
            extra_body={"enable_thinking": False},
        )
        
        print("   流式响应: ", end="")
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                print(chunk.choices[0].delta.content, end="", flush=True)
        print("\n   ✅ 流式输出成功!")
        return True
        
    except Exception as e:
        print(f"\n   ❌ 流式请求失败: {type(e).__name__}: {e}")
        return False


async def main():
    print("\n" + "=" * 60)
    print("  自建 API 连通性测试")
    print(f"  URL: {API_BASE_URL}")
    print("=" * 60)
    
    results = {}
    
    results["基本连接"] = await test_basic_connection()
    results["Chat Completion"] = await test_chat_completion()
    results["结构化输出"] = await test_structured_output()
    results["流式输出"] = await test_streaming()
    
    # 汇总结果
    print("\n" + "=" * 60)
    print("  测试结果汇总")
    print("=" * 60)
    
    for test_name, passed in results.items():
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"   {test_name}: {status}")
    
    all_passed = all(results.values())
    print("\n" + "=" * 60)
    if all_passed:
        print("  🎉 所有测试通过！API 连接正常")
    else:
        print("  ⚠️ 部分测试失败，请检查上面的错误信息")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
