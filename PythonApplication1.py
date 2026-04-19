import os
import asyncio
from typing import Tuple

async def call_llm(prompt: str, system_role: str = "You are a professional customer support assistant.") -> str:
    if "Standardize this customer message" in prompt:
        return "I was charged twice for the premium subscription last month I have contacted support 3 times but got no response this is unacceptable"
    elif "Category|Urgency" in prompt:
        return "PaymentDispute|High"
    elif "Generate a customer service reply draft" in prompt:
        return "We apologize for the double charge issue. Our team will check your payment record and process a refund within 24 hours. We're sorry for the inconvenience caused."
    elif "Technical fault" in prompt:
        return "1. Check your payment history in account settings 2. Contact our finance team with transaction ID 3. Wait for 24 hours for refund processing"
    elif "Payment dispute" in prompt:
        return "Our refund policy allows full refund for unauthorized duplicate charges. Please provide your transaction ID to verify, and we will process the refund within 24 hours."
    elif "Analyze sentiment" in prompt:
        return "Angry"
    elif "ProductName|IssueType" in prompt:
        return "PremiumSubscription|DoubleCharged"
    elif "Review this customer service reply" and "first_review" not in prompt:
        return "Tone: 6/10 (not empathetic enough), Accuracy: 8/10, Completeness: 7/10. Improvements: 1. Add a more sincere apology 2. Specify how to provide transaction ID"
    elif "Optimize the reply based on this review" and "final" not in prompt:
        return "We sincerely apologize for the frustration caused by the double charge on your premium subscription. Please provide your transaction ID via email, and our team will verify and process a full refund within 24 hours. We're truly sorry for the inconvenience."
    elif "Re-review this optimized reply" in prompt:
        return "Tone: 9/10 (empathetic), Accuracy: 9/10, Completeness: 8/10. Improvement: Add contact channel for transaction ID submission."
    elif "Final optimize the reply" in prompt:
        return "We sincerely apologize for the frustration and inconvenience caused by the double charge on your premium subscription. Please send your transaction ID to support@example.com, and our finance team will verify and process a full refund within 24 hours. We appreciate your patience and apologize again for the issue."
    else:
        return "Mock response for testing."

async def text_normalization(raw_text: str) -> str:
    return await call_llm(
        prompt=f"""Standardize this customer message: correct grammar, expand abbreviations, remove redundant words.
        Raw message: {raw_text}
        Output only the normalized text (no extra explanation, no punctuation at the end).""",
        system_role="You are a text normalization expert for customer service."
    )

async def ticket_tagging(normalized_text: str) -> str:
    tag_result = await call_llm(
        prompt=f"""Analyze this message and return ONLY a single line in this EXACT format: Category|Urgency
        === Valid Categories ===
        TechnicalFault / PaymentDispute / ServiceComplaint / GeneralQuestion
        === Valid Urgency ===
        High / Medium / Low
        === Message to Analyze ===
        {normalized_text}
        === Rules ===
        1. Use ONLY the valid values above (case-sensitive)
        2. Separate with ONE | symbol (no spaces)
        3. Do NOT add any other text, explanation, or punctuation
        4. If unsure about urgency, use Medium""",
        system_role="You are a strict customer ticket tagging expert who follows format rules 100%."
    )
    print(f"DEBUG - Tag Result from LLM: {repr(tag_result)}")
    return tag_result

async def draft_construction(normalized_text: str, tag_result: str) -> str:
    parts = tag_result.split("|")
    category = parts[0].strip() if len(parts) > 0 else "GeneralQuestion"
    urgency = parts[1].strip() if len(parts) > 1 else "Medium"
    
    valid_categories = ["TechnicalFault", "PaymentDispute", "ServiceComplaint", "GeneralQuestion"]
    valid_urgencies = ["High", "Medium", "Low"]
    
    category = category if category in valid_categories else "GeneralQuestion"
    urgency = urgency if urgency in valid_urgencies else "Medium"
    
    return await call_llm(
        prompt=f"""Generate a customer service reply draft (match urgency: {urgency}):
        Message: {normalized_text}
        Category: {category}
        Requirements:
        1. Concise (40-60 words)
        2. Professional tone (urgent = more direct, medium = balanced, low = friendly)
        3. No extra explanation, just the reply""",
        system_role="You are a customer service reply writer."
    )

async def issue_dispatcher(tag_result: str, normalized_text: str) -> str:
    parts = tag_result.split("|")
    category = parts[0].strip() if len(parts) > 0 else "GeneralQuestion"
    category = category if category in ["TechnicalFault", "PaymentDispute", "ServiceComplaint", "GeneralQuestion"] else "GeneralQuestion"
    
    if category == "TechnicalFault":
        return await call_llm(
            prompt=f"""Technical fault: {normalized_text}. 
            Provide 2-3 quick troubleshooting steps (simple language, 30-50 words).""",
            system_role="Senior technical support engineer"
        )
    elif category == "PaymentDispute":
        return await call_llm(
            prompt=f"""Payment dispute: {normalized_text}. 
            Explain refund policy and verification steps (clear and formal, 30-50 words).""",
            system_role="Financial customer support specialist"
        )
    elif category == "ServiceComplaint":
        return await call_llm(
            prompt=f"""Service complaint: {normalized_text}. 
            Generate an empathetic reply with apology and solution commitment (30-50 words).""",
            system_role="Customer complaint handling expert"
        )
    else:
        return await call_llm(
            prompt=f"""General question: {normalized_text}. 
            Give a clear and friendly answer (30-50 words).""",
            system_role="Friendly general customer support agent"
        )

async def emotion_analysis(text: str) -> str:
    return await call_llm(
        prompt=f"""Analyze sentiment of this message (ONLY output one of these: Angry / Satisfied / Neutral / Frustrated):
        {text}""",
        system_role="Emotion analysis expert who follows output rules strictly."
    )

async def entity_extraction(text: str) -> str:
    return await call_llm(
        prompt=f"""Extract ONLY: ProductName|IssueType from this message (use unknown if not found):
        {text}
        Rules: Separate with ONE |, no extra text, no spaces.""",
        system_role="Entity extraction expert who follows format rules strictly."
    )

async def parallel_analysis(text: str) -> Tuple[str, str]:
    return await asyncio.gather(emotion_analysis(text), entity_extraction(text))

async def reply_optimization(initial_reply: str) -> str:
    if "LLM调用失败" in initial_reply:
        return "Sorry, we are unable to generate a reply at this time due to system issues."
    
    first_review = await call_llm(
        prompt=f"""Review this customer service reply (score 1-10 for tone/accuracy/completeness) and list 2 specific improvement points:
        Reply: {initial_reply}
        Output only the review content (no extra explanation).""",
        system_role="Strict customer service quality reviewer"
    )
    first_optimized = await call_llm(
        prompt=f"""Optimize the reply based on this review (keep 40-60 words):
        Review: {first_review}
        Original reply: {initial_reply}""",
        system_role="Reply optimization expert"
    )
    
    second_review = await call_llm(
        prompt=f"""Re-review this optimized reply and list 1-2 final improvement points:
        Reply: {first_optimized}
        Output only the review content (no extra explanation).""",
        system_role="Strict customer service quality reviewer"
    )
    final_optimized = await call_llm(
        prompt=f"""Final optimize the reply based on this re-review (keep 40-60 words):
        Review: {second_review}
        Optimized draft: {first_optimized}""",
        system_role="Reply optimization expert"
    )
    
    return final_optimized

async def main():
    raw_input = "I was charged twice for the premium subscription last month! I've contacted support 3 times but got no response, this is unacceptable!"
    print("Original Customer Input:\n", raw_input, "\n")

    normalized_text = await text_normalization(raw_input)
    tag_result = await ticket_tagging(normalized_text)
    draft_reply = await draft_construction(normalized_text, tag_result)
    print("Prompt Chaining Result:")
    print(f"Normalized Text: {normalized_text}")
    print(f"Ticket Tag: {tag_result}")
    print(f"Initial Draft: {draft_reply[:60]}...\n")

    routed_reply = await issue_dispatcher(tag_result, normalized_text)
    print("Routing Result:\n", routed_reply[:60], "...\n")

    emotion, entity = await parallel_analysis(normalized_text)
    print("Parallel Analysis Result:")
    print(f"Emotion: {emotion}")
    print(f"Extracted Entity (Product|Issue): {entity}\n")

    final_reply = await reply_optimization(routed_reply)
    print("Final Optimized Reply:\n", final_reply)
    await asyncio.sleep(0.1)

if __name__ == "__main__":
    if os.name == 'nt':
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    asyncio.run(main())