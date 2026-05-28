import express from 'express';
import cors from 'cors';
import dotenv from 'dotenv';
import { createClient } from '@supabase/supabase-js';
import Groq from 'groq-sdk';
import { pipeline } from '@xenova/transformers';

dotenv.config();

const app = express();
app.use(cors());
app.use(express.json());

// 1. Initialize Clients
const supabase = createClient(
  process.env.SUPABASE_URL,
  process.env.SUPABASE_SERVICE_KEY
);

const groq = new Groq({
  apiKey: process.env.GROQ_API_KEY,
});

// 2. Initialize Local Embedding Model
let extractor;
(async () => {
  console.log("Loading local embedding model...");
  extractor = await pipeline('feature-extraction', 'Xenova/paraphrase-multilingual-MiniLM-L12-v2');
  console.log("Local model loaded successfully.");
})();

// --- RAG ENDPOINT ---
app.post('/api/ask', async (req, res) => {
  try {
    // Accept both the new query and the conversational history from the mobile app
    const { query, history = [] } = req.body;

    // --- NEW LOGGING SECTION ---
    console.log("\n========== INCOMING REQUEST ==========");
    console.log("New Query:", query);
    console.log(`History Array (${history.length} messages):`);
    if (history.length > 0) {
      console.log(JSON.stringify(history, null, 2));
    } else {
      console.log("No history provided (Empty array).");
    }
    console.log("======================================\n");
    // ---------------------------

    if (!query) {
      return res.status(400).json({ error: 'Query is required' });
    }

    if (!extractor) {
        return res.status(503).json({ error: "Model is still loading, please wait." });
    }

    // Keep only the last 6 messages to save tokens and prevent context bloat (Sliding Window)
    const recentHistory = history.slice(-6);

    // STEP 0: Query Optimization (Translate Hinglish to formal Hindi for better Vector Match)
    const optimizationCompletion = await groq.chat.completions.create({
      messages: [
        {
          role: "system",
          content: "आप एक सर्च क्वेरी ऑप्टिमाइज़र हैं। यूज़र की हिंग्लिश या टूटी-फूटी हिंदी क्वेरी को शुद्ध और स्पष्ट हिंदी (देवनागरी लिपि) में बदलें। केवल अनुवादित टेक्स्ट दें, कोई और शब्द नहीं।"
        },
        { role: "user", content: query }
      ],
      model: "llama-3.1-8b-instant", 
      temperature: 0,
    });

    const optimizedQuery = optimizationCompletion.choices[0]?.message?.content?.trim() || query;
    console.log("Optimized Query for Vector Search:", optimizedQuery);

    // STEP 1: Generate embedding locally using the optimized query
    const output = await extractor(optimizedQuery, { pooling: 'mean', normalize: true });
    const queryVector = Array.from(output.data);

    // STEP 2: Retrieve from Supabase
    const { data: chunks, error } = await supabase.rpc(
      'match_debate_chunks',
      {
        query_embedding: queryVector,
        match_threshold: 0.25,
        match_count: 20,
      }
    );

    if (error) throw error;

    let context = "";
    if (chunks && chunks.length > 0) {
      context = chunks.map((c) => c.content).join('\n\n---\n\n');
    }
    console.log("\n--- WHAT THE LLM SEES ---");
    console.log(context || "NO CONTEXT FOUND");
    console.log("-------------------------\n");
    // STEP 3: Hybrid Hindi System Prompt Instructions
    const systemInstruction = `
आप एक सहायक AI हैं जो आम नागरिकों की मदद करता है।
आपके पास यूज़र के सवालों का जवाब देने के लिए 'संसद की जानकारी' (CONTEXT) दी जाएगी।

नियम:
1. जवाब हमेशा सरल और आसान हिंदी में दें।
2. **वर्तमान** संसद सत्र, ताज़ा बहस, या नई सरकारी योजनाओं के लिए केवल CONTEXT का ही उपयोग करें। अगर CONTEXT में जवाब नहीं है, तो साफ कहें: "क्षमा करें, संसद की कार्यवाही के रिकॉर्ड में मुझे इसकी जानकारी नहीं मिली।"
3. **इतिहास और सामान्य ज्ञान की छूट (History & General Knowledge Exception):** अगर यूज़र कोई ऐतिहासिक तथ्य (जैसे: भारत का पहला प्रधानमंत्री/राष्ट्रपति कौन था), या बुनियादी सामान्य ज्ञान पूछता है जो CONTEXT में नहीं है, तो बिना संकोच के अपनी सटीक जानकारी के आधार पर छोटा और सही उत्तर दें।
4. कभी भी अपनी तरफ से कोई झूठा तथ्य न बनाएं।
`;

    const finalUserMessage = `
संसद की जानकारी (CONTEXT):
${context}

वर्तमान सवाल:
${query}
`;

    // STEP 4: Groq LLM Call with Context and History injected
    const chatCompletion = await groq.chat.completions.create({
      messages: [
        { role: "system", content: systemInstruction.trim() },
        ...recentHistory, // The mobile app's chat history goes here
        { role: "user", content: finalUserMessage.trim() }
      ],
      model: "llama-3.3-70b-versatile",
      temperature: 0, // Keeps facts strict and prevents hallucinations
    });

    const responseText = chatCompletion.choices[0]?.message?.content || "कोई उत्तर नहीं मिला।";

    // STEP 5: Send response back to the client
    res.json({
      answer: responseText,
      sources: chunks ? chunks.map((c) => ({
        id: c.id,
        similarity: c.similarity,
      })) : [],
    });

  } catch (err) {
    console.error("RAG Error FULL:", err);
    res.status(500).json({ error: err.message });
  }
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => console.log(`Sansad AI Backend running on port ${PORT}`));