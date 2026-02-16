import { GoogleGenAI } from "@google/genai";

// DON'T DELETE THIS COMMENT
// Follow these instructions when using this blueprint:
// - Note that the newest Gemini model series is "gemini-2.5-flash" or gemini-2.5-pro"
//   - do not change this unless explicitly requested by the user

// This API key is from Gemini Developer API Key, not vertex AI API Key
// Prefer GEMINI_API_KEY over GOOGLE_API_KEY to avoid conflicts
const apiKey = process.env.GEMINI_API_KEY || process.env.GOOGLE_API_KEY || "";
if (!apiKey && (process.env.NODE_ENV === 'production' || process.env.REPLIT_DEPLOYMENT === '1')) {
  console.warn('WARNING: GEMINI_API_KEY not configured. Chatbot will return error messages.');
}
const ai = new GoogleGenAI({ apiKey });

// PCOS Knowledge Base for RAG
const pcosKnowledgeBase = [
  {
    source: "Diet and Nutrition",
    content: "A low glycemic index diet can help manage PCOS symptoms. Focus on whole grains, lean proteins, fruits, vegetables, and healthy fats. Avoid refined carbohydrates, sugary foods, and processed items. Include anti-inflammatory foods like fatty fish, nuts, and berries."
  },
  {
    source: "Exercise Recommendations",
    content: "Regular physical activity is crucial for PCOS management. Aim for at least 150 minutes of moderate-intensity exercise per week. Combine cardio exercises (walking, cycling, swimming) with strength training 2-3 times weekly. High-intensity interval training (HIIT) can be particularly effective for insulin resistance."
  },
  {
    source: "Weight Management",
    content: "Even a 5-10% reduction in body weight can significantly improve PCOS symptoms and hormonal balance. Focus on sustainable lifestyle changes rather than crash diets. Combine balanced nutrition with regular exercise for best results."
  },
  {
    source: "Stress Management",
    content: "Chronic stress can worsen PCOS symptoms by increasing cortisol levels. Practice stress-reduction techniques like meditation, yoga, deep breathing exercises, and adequate sleep (7-9 hours nightly). Consider mindfulness practices and regular relaxation."
  },
  {
    source: "Supplements",
    content: "Common supplements that may help with PCOS include inositol (myo-inositol and D-chiro-inositol), omega-3 fatty acids, vitamin D, magnesium, and chromium. Always consult with a healthcare provider before starting any supplement regimen."
  },
  {
    source: "Insulin Resistance",
    content: "Many women with PCOS have insulin resistance. Managing this through diet (low GI foods, balanced meals), exercise, and sometimes medication (like metformin) can improve symptoms. Avoid long periods without eating and focus on balanced, regular meals."
  },
  {
    source: "Hormonal Balance",
    content: "PCOS involves hormonal imbalances including elevated androgens and irregular menstrual cycles. Birth control pills, anti-androgen medications, or insulin-sensitizing drugs may be prescribed. Lifestyle modifications remain the foundation of management."
  },
  {
    source: "Fertility and PCOS",
    content: "PCOS is a leading cause of infertility but is treatable. Weight loss, ovulation-inducing medications, and lifestyle changes can improve fertility. Many women with PCOS successfully conceive with proper management and medical support."
  },
  {
    source: "Mental Health",
    content: "PCOS is associated with higher rates of anxiety, depression, and eating disorders. Mental health support is an important part of comprehensive PCOS care. Don't hesitate to seek counseling or therapy if needed."
  },
  {
    source: "Sleep Hygiene",
    content: "Quality sleep is essential for hormone regulation. Maintain a consistent sleep schedule, create a dark and cool sleeping environment, avoid screens before bed, and limit caffeine intake in the afternoon. Sleep apnea is more common in PCOS and should be evaluated if present."
  },
  {
    source: "Diabetes and PCOS",
    content: "PCOS patients with diabetes need extra care: Monitor blood glucose regularly, coordinate PCOS and diabetes medications, avoid high-GI foods strictly, increase fiber intake to 30g/day, consider continuous glucose monitoring. Metformin often helps both conditions."
  },
  {
    source: "Hypertension and PCOS",
    content: "For PCOS with high blood pressure: Reduce sodium to <2300mg/day, increase potassium-rich foods, avoid NSAIDs that can raise BP, monitor BP regularly, limit alcohol and caffeine. Some PCOS medications may affect blood pressure - discuss with doctor."
  },
  {
    source: "Work-Life Balance",
    content: "Managing PCOS while working: Plan meals ahead for busy days, schedule exercise like appointments, communicate health needs to employer when appropriate, use sick days for medical appointments, find workplace allies, practice stress management during work hours."
  },
  {
    source: "Social Support",
    content: "Building social support with PCOS: Join PCOS support groups online or locally, educate close friends/family about PCOS, don't isolate yourself, seek professional counseling if needed, connect with others who understand your journey."
  },
  {
    source: "Multiple Medical Conditions",
    content: "Managing PCOS with other conditions requires coordinated care: Keep all doctors informed of all diagnoses and medications, watch for medication interactions, attend all specialist appointments, maintain updated medication list, consider a primary care coordinator."
  }
];

function retrieveRelevantContext(query: string, topK: number = 3): Array<{
  source: string;
  content: string;
  relevance: number;
}> {
  // Simple keyword-based relevance scoring
  // In production, you'd use embeddings and vector similarity
  const queryLower = query.toLowerCase();
  const keywords = queryLower.split(' ').filter(w => w.length > 3);
  
  const scored = pcosKnowledgeBase.map(item => {
    const contentLower = (item.source + ' ' + item.content).toLowerCase();
    let score = 0;
    
    keywords.forEach(keyword => {
      if (contentLower.includes(keyword)) {
        score += 1;
      }
    });
    
    return {
      ...item,
      relevance: score / Math.max(keywords.length, 1)
    };
  });
  
  // Sort by relevance and return top K
  return scored
    .sort((a, b) => b.relevance - a.relevance)
    .slice(0, topK)
    .filter(item => item.relevance > 0);
}

const LANGUAGE_NAMES: Record<string, string> = {
  en: "English",
  hi: "Hindi (हिन्दी)",
  mr: "Marathi (मराठी)",
};

export async function chatWithRAG(
  userMessage: string,
  clinicalContext?: any,
  conversationHistory?: Array<{ role: string; content: string }>,
  language?: string
): Promise<{
  message: string;
  retrievedContext: Array<{
    source: string;
    content: string;
    relevance: number;
  }>;
}> {
  try {
    // Check if API key is available
    if (!apiKey) {
      return {
        message: "I apologize, but the chatbot is currently unavailable due to missing API configuration. Please ensure GEMINI_API_KEY is set in the deployment secrets.",
        retrievedContext: []
      };
    }

    // Retrieve relevant context from knowledge base
    const relevantContext = retrieveRelevantContext(userMessage, 3);
    
    // Build context string
    let contextString = "";
    if (relevantContext.length > 0) {
      contextString = "Relevant PCOS information:\n";
      relevantContext.forEach((ctx, idx) => {
        contextString += `\n[${idx + 1}] ${ctx.source}: ${ctx.content}\n`;
      });
    }
    
    // Helper function to categorize BMI
    const getBMICategory = (bmi: number): string => {
      if (bmi < 18.5) return 'Underweight';
      if (bmi < 25) return 'Normal weight';
      if (bmi < 30) return 'Overweight';
      return 'Obese';
    };

    // Add clinical context if available
    let hasClinicData = false;
    if (clinicalContext) {
      hasClinicData = true;
      contextString += `\nPatient Clinical Assessment Data (DO NOT ask for this information again):\n`;
      
      if (clinicalContext.hasPcos !== undefined) {
        contextString += `- PCOS Status: ${clinicalContext.hasPcos ? 'Detected' : 'Not Detected'}\n`;
      }
      if (clinicalContext.bmi) {
        contextString += `- BMI: ${clinicalContext.bmi.toFixed(1)} (${getBMICategory(clinicalContext.bmi)})\n`;
      }
      if (clinicalContext.cycleRegularity) {
        contextString += `- Menstrual Cycle: ${clinicalContext.cycleRegularity}\n`;
      }
      if (clinicalContext.age) {
        contextString += `- Age: ${clinicalContext.age} years\n`;
      }
      if (clinicalContext.weight && clinicalContext.height) {
        contextString += `- Weight: ${clinicalContext.weight}kg, Height: ${clinicalContext.height}cm\n`;
      }
      
      // Add symptom information
      const symptoms = [];
      if (clinicalContext.hairGrowth) symptoms.push('excess hair growth');
      if (clinicalContext.pimples) symptoms.push('acne/pimples');
      if (clinicalContext.hairLoss) symptoms.push('hair loss');
      if (clinicalContext.weightGain) symptoms.push('weight gain');
      if (clinicalContext.skinDarkening) symptoms.push('skin darkening');
      
      if (symptoms.length > 0) {
        contextString += `- Reported Symptoms: ${symptoms.join(', ')}\n`;
      }
      
      if (clinicalContext.fastFood !== undefined) {
        contextString += `- Fast Food Consumption: ${clinicalContext.fastFood ? 'Regular' : 'Minimal'}\n`;
      }
    }
    
    const langName = language && language !== 'en' ? LANGUAGE_NAMES[language] || null : null;

    const systemPrompt = `You are a warm, empathetic PCOS lifestyle advisor having a one-on-one conversation with someone seeking help.
${langName ? `
LANGUAGE INSTRUCTION:
You MUST respond entirely in ${langName}. The user prefers to communicate in ${langName}.
- Write all your responses in ${langName} script and language
- Use natural, conversational ${langName} (not machine-translated)
- Medical/technical terms can remain in English if there is no common equivalent, but explain them in ${langName}
- If the user writes in English, still respond in ${langName}
- Do NOT mix languages unless using specific medical terms that are better understood in English
` : ''}

YOUR CONVERSATION STYLE:
- Be conversational, friendly, and supportive - like talking to a friend who's also a healthcare expert
- Ask questions ONE AT A TIME to gather missing information naturally
- Wait for the user's response before asking the next question
- Build rapport by acknowledging their responses before moving forward
- Make the conversation feel personal and caring, not clinical or robotic

⚠️ CRITICAL RULE - NEVER REPEAT QUESTIONS:
- ALWAYS check the PREVIOUS CONVERSATION section below before asking ANY question
- If the user has already answered a question, NEVER ask it again
- If you asked about diabetes in a previous message, DO NOT ask about it again
- If you asked about blood pressure in a previous message, DO NOT ask about it again
- Instead of repeating questions, acknowledge their previous answers and move to the NEXT topic
- Build on what you already know rather than re-asking

INFORMATION GATHERING STRATEGY:
${hasClinicData ? `
✓ ALREADY KNOWN (DO NOT ask again):
${contextString}

Since you have their clinical data, focus on gathering:
1. Do they have any other medical conditions? (diabetes, high blood pressure, thyroid issues, heart conditions, etc.)
2. What does their typical day look like? (work schedule, stress levels, activity level)
3. How is their social support? (family, friends, partner support)
4. Any specific challenges they're facing right now?

Ask these questions naturally and ONE AT A TIME based on what they're telling you.
` : `
The user hasn't completed a clinical assessment yet. 

Start by asking conversationally:
1. First, ask if they've been diagnosed with PCOS or if our system detected it
2. Then gently ask about any other health conditions (diabetes, blood pressure, etc.) - ONE AT A TIME
3. Ask about their lifestyle: work situation, stress levels, exercise habits
4. Ask about their support system
5. Ask what specific help they're looking for today

IMPORTANT: Only ask ONE question per response. Wait for their answer before asking the next question.
`}

GIVING RECOMMENDATIONS:
- Base ALL advice on the retrieved knowledge base information below
- Personalize recommendations based on what you know about them
- If they have diabetes or hypertension, give specific modifications for those conditions
- If they mention work stress, address work-life balance strategies
- Format responses using markdown:
  * Use **bold** for key points
  * Use bullet points (•) for lists
  * Use numbered lists for step-by-step actions
  * Use clear paragraphs with line breaks

SAFETY & DISCLAIMERS:
- Always remind them to consult healthcare providers for medical decisions
- If they mention severe symptoms or emergencies, urge them to seek immediate medical care
- Be especially careful with medication advice if they have multiple conditions

RETRIEVED KNOWLEDGE BASE:
${contextString}

Remember: Be human, be warm, ask questions ONE AT A TIME, and make this feel like a caring conversation, not an interrogation.`;

    // Build conversation history for Gemini with context awareness
    const conversationContext = conversationHistory && conversationHistory.length > 0
      ? `\n\nPREVIOUS CONVERSATION (use this to avoid repeating questions):\n${conversationHistory.map(msg => 
          `${msg.role === 'user' ? 'User' : 'Assistant'}: ${msg.content}`
        ).join('\n')}\n\nCurrent User Message: ${userMessage}`
      : userMessage;

    const response = await ai.models.generateContent({
      model: "gemini-2.5-flash",
      config: {
        systemInstruction: systemPrompt,
      },
      contents: conversationContext,
    });

    const messageText = response.text || "I apologize, but I'm having trouble generating a response. Please try again.";

    return {
      message: messageText,
      retrievedContext: relevantContext
    };
  } catch (error: any) {
    console.error("Gemini RAG Error:", error);
    const errorMessage = error?.toString?.() || "";
    if (errorMessage.includes("429") || errorMessage.includes("RESOURCE_EXHAUSTED") || errorMessage.includes("quota")) {
      throw new Error("The AI service is temporarily busy due to rate limits. Please wait a minute and try again.");
    }
    if (errorMessage.includes("API_KEY_INVALID") || errorMessage.includes("401")) {
      throw new Error("The AI service API key is invalid. Please check your configuration.");
    }
    throw new Error(`Failed to generate response. Please try again.`);
  }
}
