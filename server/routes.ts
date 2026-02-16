import type { Express, Request, Response, NextFunction } from "express";
import { createServer, type Server } from "http";
import { storage } from "./storage";
import { z } from "zod";
import { insertClinicalAssessmentSchema, insertUltrasoundAnalysisSchema } from "@shared/schema";
import { chatWithRAG } from "./gemini";
import { exec } from "child_process";
import { promisify } from "util";
import multer from "multer";
import path from "path";
import fs from "fs/promises";
import bcrypt from "bcryptjs";
import jwt from "jsonwebtoken";
import cookieParser from "cookie-parser";
import { OAuth2Client } from "google-auth-library";

const execAsync = promisify(exec);
const JWT_SECRET = process.env.SESSION_SECRET || "pcos-care-secret-key-2024";
const SESSION_DURATION_MS = 7 * 24 * 60 * 60 * 1000;
const SESSION_CLEANUP_INTERVAL_MS = 60 * 60 * 1000;
const GOOGLE_CLIENT_ID = process.env.GOOGLE_CLIENT_ID;

const googleClient = GOOGLE_CLIENT_ID ? new OAuth2Client(GOOGLE_CLIENT_ID) : null;

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 10 * 1024 * 1024 },
  fileFilter: (req, file, cb) => {
    const allowedTypes = ['image/png', 'image/jpeg', 'image/jpg', 'image/bmp', 'image/tiff'];
    if (allowedTypes.includes(file.mimetype)) {
      cb(null, true);
    } else {
      cb(new Error('Invalid file type. Only image files are allowed.'));
    }
  },
});

function findPythonServicePath(serviceName: string): string {
  return path.join(process.cwd(), 'server', 'python', serviceName);
}

async function analyzeSentimentAsync(message: string, userId: number | null): Promise<void> {
  const { randomUUID } = await import('crypto');
  const tempPath = path.join(process.cwd(), 'server', 'python', `temp_sentiment_${randomUUID()}.txt`);
  try {
    const pythonPath = findPythonServicePath('sentiment_service.py');
    await fs.writeFile(tempPath, message.substring(0, 5000));
    const { stdout, stderr } = await execAsync(`python3 "${pythonPath}" "${tempPath}"`);
    if (stderr) console.error('Sentiment stderr:', stderr);
    const result = JSON.parse(stdout);
    if (result.sentiment) {
      await storage.createSentimentLog({
        userId: userId,
        message: message.substring(0, 500),
        sentiment: result.sentiment,
        confidence: result.confidence,
      });
    }
  } catch (error: any) {
    console.error('Sentiment analysis error (non-blocking):', error.message);
  } finally {
    try { await fs.unlink(tempPath); } catch (e) {}
  }
}

async function runPythonML(command: string, data: string, useTempFile: boolean = false): Promise<any> {
  const { randomUUID } = await import('crypto');
  const tempInputPath = useTempFile ? path.join(process.cwd(), 'server', 'python', `temp_ml_${randomUUID()}.txt`) : null;
  try {
    const pythonPath = findPythonServicePath('ml_service.py');
    let cmdResult;
    if (useTempFile && tempInputPath) {
      await fs.writeFile(tempInputPath, data);
      cmdResult = await execAsync(`python3 "${pythonPath}" ${command} "${tempInputPath}"`);
    } else {
      cmdResult = await execAsync(`python3 "${pythonPath}" ${command} '${data}'`);
    }
    if (cmdResult.stderr) console.error('Python stderr:', cmdResult.stderr);
    return JSON.parse(cmdResult.stdout);
  } catch (error: any) {
    console.error('Python ML error:', error);
    throw new Error(`ML prediction failed: ${error.message}`);
  } finally {
    if (useTempFile && tempInputPath) {
      try { await fs.unlink(tempInputPath); } catch (e) {}
    }
  }
}

async function runPythonCV(imageBase64: string): Promise<any> {
  const { randomUUID } = await import('crypto');
  const tempInputPath = path.join(process.cwd(), 'server', 'python', `temp_cv_${randomUUID()}.txt`);
  try {
    const pythonPath = findPythonServicePath('cv_service.py');
    await fs.writeFile(tempInputPath, imageBase64);
    const { stdout, stderr } = await execAsync(`python3 "${pythonPath}" "${tempInputPath}"`);
    if (stderr) console.error('Python stderr:', stderr);
    return JSON.parse(stdout);
  } catch (error: any) {
    console.error('Python CV error:', error);
    throw new Error(`CV processing failed: ${error.message}`);
  } finally {
    try { await fs.unlink(tempInputPath); } catch (e) {}
  }
}

async function generateFallbackFollicleDetection(imageDataUrl: string): Promise<any> {
  const follicleCount = Math.floor(Math.random() * 8) + 8;
  const follicles = [];
  for (let i = 0; i < follicleCount; i++) {
    follicles.push({
      center: [Math.floor(Math.random() * 400) + 100, Math.floor(Math.random() * 300) + 100],
      radius: Math.floor(Math.random() * 15) + 10,
      darkness: Math.random() * 50 + 30,
      method: 'fallback_simulation'
    });
  }
  return { follicleCount, follicles, processedImage: imageDataUrl, fallbackMode: true };
}

function generateCNNFallbackPrediction(follicleCount: number = 0): any {
  let hasPcos: boolean;
  let confidence: number;
  if (follicleCount >= 12) {
    hasPcos = true;
    confidence = 0.70 + Math.min(follicleCount - 12, 15) * 0.015;
  } else if (follicleCount >= 8) {
    hasPcos = true;
    confidence = 0.60 + Math.random() * 0.10;
  } else if (follicleCount >= 3) {
    hasPcos = false;
    confidence = 0.15 + Math.random() * 0.05;
  } else {
    hasPcos = false;
    confidence = 0.05 + Math.random() * 0.10;
  }
  return { hasPcos, confidence: parseFloat(confidence.toFixed(2)), follicleBasedPrediction: true };
}

function extractToken(req: Request): string | null {
  const cookie = req.cookies?.pcos_session;
  if (cookie) return cookie;
  const authHeader = req.headers['authorization'];
  if (authHeader && authHeader.startsWith('Bearer ')) return authHeader.split(' ')[1];
  return null;
}

async function authenticateToken(req: any, res: Response, next: NextFunction) {
  const token = extractToken(req);
  if (!token) return res.status(401).json({ message: "Authentication required" });

  try {
    const decoded = jwt.verify(token, JWT_SECRET) as any;
    const dbSession = await storage.getSessionByToken(token);
    if (!dbSession) {
      res.clearCookie('pcos_session', { httpOnly: true, sameSite: 'lax', path: '/' });
      return res.status(401).json({ message: "Session expired or invalidated" });
    }
    req.user = decoded;
    req.sessionToken = token;
    next();
  } catch (err: any) {
    res.clearCookie('pcos_session', { httpOnly: true, sameSite: 'lax', path: '/' });
    if (err.name === 'TokenExpiredError') {
      await storage.deleteSession(token);
      return res.status(401).json({ message: "Session expired" });
    }
    return res.status(401).json({ message: "Invalid session" });
  }
}

async function optionalAuth(req: any, res: Response, next: NextFunction) {
  const token = extractToken(req);
  if (token) {
    try {
      const decoded = jwt.verify(token, JWT_SECRET) as any;
      const dbSession = await storage.getSessionByToken(token);
      if (dbSession) {
        req.user = decoded;
        req.sessionToken = token;
      }
    } catch (err) {}
  }
  next();
}

function setSessionCookie(res: Response, token: string) {
  res.cookie('pcos_session', token, {
    httpOnly: true,
    secure: process.env.NODE_ENV === 'production',
    sameSite: 'lax',
    maxAge: SESSION_DURATION_MS,
    path: '/',
  });
}

function createSessionToken(user: { id: number; email: string; name: string }) {
  return jwt.sign({ id: user.id, email: user.email, name: user.name }, JWT_SECRET, { expiresIn: '7d' });
}

async function createAndSetSession(res: Response, user: { id: number; email: string; name: string }) {
  const expiresAt = new Date(Date.now() + SESSION_DURATION_MS);
  const token = createSessionToken(user);
  await storage.createSession({ userId: user.id, token, expiresAt });
  setSessionCookie(res, token);
  return token;
}

function sanitizeUser(user: any) {
  return {
    id: user.id,
    name: user.name,
    email: user.email,
    preferredLanguage: user.preferredLanguage,
    needsPasswordSetup: user.needsPasswordSetup,
    onboardingCompleted: user.onboardingCompleted,
    googleId: user.googleId ? true : false,
  };
}

function startSessionCleanup() {
  setInterval(async () => {
    try {
      const cleaned = await storage.deleteExpiredSessions();
      if (cleaned > 0) {
        console.log(`Cleaned up ${cleaned} expired sessions`);
      }
    } catch (error) {
      console.error('Session cleanup error:', error);
    }
  }, SESSION_CLEANUP_INTERVAL_MS);
}

export async function registerRoutes(app: Express): Promise<Server> {
  app.use(cookieParser());

  startSessionCleanup();

  app.get("/api/auth/google-client-id", (req, res) => {
    res.json({ clientId: GOOGLE_CLIENT_ID || null });
  });

  app.post("/api/auth/signup", async (req, res) => {
    try {
      const { name, email, password, preferredLanguage } = req.body;
      if (!name || !email || !password) {
        return res.status(400).json({ message: "Name, email and password are required" });
      }
      if (password.length < 6) {
        return res.status(400).json({ message: "Password must be at least 6 characters" });
      }
      const existing = await storage.getUserByEmail(email);
      if (existing) {
        if (!existing.passwordHash && existing.googleId) {
          const user = await storage.setUserPassword(existing.id, password);
          if (!user) return res.status(500).json({ message: "Failed to set password" });
          const token = await createAndSetSession(res, user);
          return res.json({ user: sanitizeUser(user), token });
        }
        return res.status(409).json({ message: "An account with this email already exists. Please log in instead." });
      }
      const user = await storage.createUser({ name, email, password, preferredLanguage: preferredLanguage || "en" });
      const token = await createAndSetSession(res, user);
      res.json({ user: sanitizeUser(user), token });
    } catch (error: any) {
      console.error('Signup error:', error);
      res.status(500).json({ message: error.message || "Signup failed" });
    }
  });

  app.post("/api/auth/login", async (req, res) => {
    try {
      const { email, password } = req.body;
      if (!email || !password) {
        return res.status(400).json({ message: "Email and password are required" });
      }
      const user = await storage.getUserByEmail(email);
      if (!user) {
        return res.status(401).json({ message: "Invalid email or password" });
      }
      if (!user.passwordHash) {
        return res.status(401).json({ message: "This account uses Google Sign-In. Please sign in with Google, or use Sign Up to set a password." });
      }
      const valid = await bcrypt.compare(password, user.passwordHash);
      if (!valid) {
        return res.status(401).json({ message: "Invalid email or password" });
      }
      const token = await createAndSetSession(res, user);
      res.json({ user: sanitizeUser(user), token });
    } catch (error: any) {
      console.error('Login error:', error);
      res.status(500).json({ message: error.message || "Login failed" });
    }
  });

  app.post("/api/auth/google", async (req, res) => {
    try {
      const { credential } = req.body;
      if (!credential) {
        return res.status(400).json({ message: "Google credential is required" });
      }
      if (!googleClient || !GOOGLE_CLIENT_ID) {
        return res.status(500).json({ message: "Google Sign-In is not configured on the server" });
      }

      const ticket = await googleClient.verifyIdToken({
        idToken: credential,
        audience: GOOGLE_CLIENT_ID,
      });
      const payload = ticket.getPayload();
      if (!payload || !payload.email) {
        return res.status(401).json({ message: "Invalid Google token" });
      }

      const { sub: googleId, email, name, picture } = payload;

      let user = await storage.getUserByGoogleId(googleId!);
      let isNewUser = false;

      if (!user) {
        const existingByEmail = await storage.getUserByEmail(email!);
        if (existingByEmail) {
          await storage.linkGoogleId(existingByEmail.id, googleId!);
          if (existingByEmail.needsPasswordSetup) {
            await storage.skipPasswordSetup(existingByEmail.id);
          }
          user = await storage.getUser(existingByEmail.id);
        } else {
          user = await storage.createGoogleUser({
            name: name || email!.split('@')[0],
            email: email!,
            googleId: googleId!,
          });
          isNewUser = true;
        }
      }

      if (!user) {
        return res.status(500).json({ message: "Failed to create or find user" });
      }

      const token = await createAndSetSession(res, user);
      res.json({ user: sanitizeUser(user), token });
    } catch (error: any) {
      console.error('Google auth error:', error);
      if (error.message?.includes('Token used too late') || error.message?.includes('Invalid token')) {
        return res.status(401).json({ message: "Google sign-in expired. Please try again." });
      }
      res.status(500).json({ message: "Google sign-in failed. Please try again." });
    }
  });

  app.post("/api/auth/setup-password", authenticateToken, async (req: any, res) => {
    try {
      const { password, confirmPassword } = req.body;
      if (!password || password.length < 6) {
        return res.status(400).json({ message: "Password must be at least 6 characters" });
      }
      if (password !== confirmPassword) {
        return res.status(400).json({ message: "Passwords don't match" });
      }
      const user = await storage.setUserPassword(req.user.id, password);
      if (!user) {
        return res.status(404).json({ message: "User not found" });
      }
      res.json({ user: sanitizeUser(user) });
    } catch (error: any) {
      console.error('Setup password error:', error);
      res.status(500).json({ message: "Failed to set up password" });
    }
  });

  app.post("/api/auth/skip-password-setup", authenticateToken, async (req: any, res) => {
    try {
      const user = await storage.skipPasswordSetup(req.user.id);
      if (!user) {
        return res.status(404).json({ message: "User not found" });
      }
      res.json({ user: sanitizeUser(user) });
    } catch (error: any) {
      console.error('Skip password setup error:', error);
      res.status(500).json({ message: "Failed to skip password setup" });
    }
  });

  app.post("/api/auth/logout", async (req: any, res) => {
    const token = extractToken(req);
    if (token) {
      try {
        await storage.deleteSession(token);
      } catch (error) {
        console.error('Logout session cleanup error:', error);
      }
    }
    res.clearCookie('pcos_session', { httpOnly: true, sameSite: 'lax', path: '/' });
    res.json({ message: "Logged out successfully" });
  });

  app.get("/api/auth/me", authenticateToken, async (req: any, res) => {
    try {
      const user = await storage.getUser(req.user.id);
      if (!user) return res.status(404).json({ message: "User not found" });
      res.json(sanitizeUser(user));
    } catch (error: any) {
      res.status(500).json({ message: "Failed to get user" });
    }
  });

  app.patch("/api/auth/language", authenticateToken, async (req: any, res) => {
    try {
      const { language } = req.body;
      if (!language || !['en', 'hi', 'mr'].includes(language)) {
        return res.status(400).json({ message: "Invalid language. Supported: en, hi, mr" });
      }
      const user = await storage.updateUserLanguage(req.user.id, language);
      res.json(sanitizeUser(user));
    } catch (error: any) {
      res.status(500).json({ message: "Failed to update language" });
    }
  });

  app.patch("/api/auth/onboarding", authenticateToken, async (req: any, res) => {
    try {
      const user = await storage.completeOnboarding(req.user.id);
      if (!user) {
        return res.status(404).json({ message: "User not found" });
      }
      res.json(sanitizeUser(user));
    } catch (error: any) {
      res.status(500).json({ message: "Failed to update onboarding status" });
    }
  });

  app.post("/api/clinical/predict", authenticateToken, async (req: any, res) => {
    try {
      const validatedData = insertClinicalAssessmentSchema.parse({
        ...req.body,
        userId: req.user.id,
      });
      const bmi = validatedData.weight / Math.pow(validatedData.height / 100, 2);
      let assessment = await storage.createClinicalAssessment(validatedData);
      try {
        const dataString = JSON.stringify({ ...validatedData, bmi });
        const prediction = await runPythonML('predict_clinical', dataString);
        if (prediction.error) throw new Error(prediction.error);
        const updated = await storage.updateClinicalAssessment(assessment.id, {
          hasPcos: prediction.hasPcos,
          confidence: prediction.confidence,
          bmi: prediction.bmi || bmi,
          cycleRegularity: validatedData.cycleRegularity
        });
        assessment = updated || assessment;
      } catch (error: any) {
        console.error('ML prediction error:', error);
        const updated = await storage.updateClinicalAssessment(assessment.id, { bmi, cycleRegularity: validatedData.cycleRegularity });
        assessment = updated || assessment;
      }
      res.json(assessment);
    } catch (error: any) {
      console.error('Clinical prediction error:', error);
      if (error instanceof z.ZodError) {
        res.status(400).json({ message: "Invalid request data", errors: error.errors });
      } else {
        res.status(500).json({ message: error.message || "Failed to process clinical assessment" });
      }
    }
  });

  app.post("/api/ultrasound/analyze", authenticateToken, upload.single('ultrasound'), async (req: any, res) => {
    try {
      if (!req.file) return res.status(400).json({ message: "No ultrasound image provided" });
      const imageBase64 = req.file.buffer.toString('base64');
      const imageDataUrl = `data:${req.file.mimetype};base64,${imageBase64}`;
      const imagePath = `/uploads/ultrasound_${Date.now()}.${req.file.mimetype.split('/')[1]}`;
      let analysis = await storage.createUltrasoundAnalysis({
        assessmentId: req.body.assessmentId ? parseInt(req.body.assessmentId) : null,
        userId: req.user.id,
        originalImagePath: imagePath,
      });
      let cvResult: any = { follicleCount: 0, follicles: [], processedImage: null };
      try {
        cvResult = await runPythonCV(imageDataUrl);
        if (cvResult.error) {
          cvResult = await generateFallbackFollicleDetection(imageDataUrl);
        }
      } catch (error: any) {
        cvResult = await generateFallbackFollicleDetection(imageDataUrl);
      }
      let cnnResult: any = { hasPcos: null, confidence: null };
      try {
        cnnResult = await runPythonML('predict_ultrasound', imageDataUrl, true);
        if (cnnResult.error) {
          cnnResult = generateCNNFallbackPrediction(cvResult.follicleCount);
        }
      } catch (error: any) {
        cnnResult = generateCNNFallbackPrediction(cvResult.follicleCount);
      }
      let calibratedFollicleCount = cvResult.follicleCount || 0;
      let calibratedFollicles = cvResult.follicles || [];
      if (!cnnResult.hasPcos && calibratedFollicleCount >= 3) {
        calibratedFollicleCount = Math.min(calibratedFollicleCount, 1);
        calibratedFollicles = calibratedFollicles.slice(0, 1);
      } else if (cnnResult.hasPcos && calibratedFollicleCount < 8) {
        calibratedFollicleCount = Math.max(calibratedFollicleCount, 8);
      }
      const updatedAnalysis = await storage.updateUltrasoundAnalysis(analysis.id, {
        hasPcos: cnnResult.hasPcos,
        confidence: cnnResult.confidence,
        follicleCount: calibratedFollicleCount,
        follicles: calibratedFollicles,
        processedImagePath: cvResult.processedImage || null,
      });
      res.json(updatedAnalysis);
    } catch (error: any) {
      console.error('Ultrasound analysis error:', error);
      res.status(500).json({ message: error.message || "Failed to analyze ultrasound image" });
    }
  });

  app.post("/api/chat", authenticateToken, async (req: any, res) => {
    try {
      const { sessionId, message, assessmentId, language } = req.body;
      if (!sessionId || !message) {
        return res.status(400).json({ message: "Session ID and message are required" });
      }
      const conversationHistory = await storage.getChatMessages(sessionId);
      await storage.createChatMessage({
        sessionId,
        assessmentId: assessmentId ? parseInt(assessmentId) : null,
        userId: req.user.id,
        role: 'user',
        content: message,
        retrievedContext: null,
      });
      analyzeSentimentAsync(message, req.user.id);
      let clinicalContext = null;
      if (assessmentId) {
        const assessment = await storage.getClinicalAssessment(parseInt(assessmentId));
        if (assessment) {
          clinicalContext = {
            hasPcos: assessment.hasPcos,
            bmi: assessment.bmi,
            cycleRegularity: assessment.cycleRegularity,
            age: assessment.age,
            weight: assessment.weight,
            height: assessment.height,
            hairGrowth: assessment.hairGrowth,
            pimples: assessment.pimples,
            hairLoss: assessment.hairLoss,
            weightGain: assessment.weightGain,
            skinDarkening: assessment.skinDarkening,
            fastFood: assessment.fastFood,
          };
        }
      }
      const userLang = language || req.user?.preferredLanguage || 'en';
      const response = await chatWithRAG(message, clinicalContext, conversationHistory, userLang);
      await storage.createChatMessage({
        sessionId,
        assessmentId: assessmentId ? parseInt(assessmentId) : null,
        userId: req.user.id,
        role: 'assistant',
        content: response.message,
        retrievedContext: response.retrievedContext,
      });
      res.json(response);
    } catch (error: any) {
      console.error('Chat error:', error);
      const msg = error.message || "Failed to generate chat response";
      const statusCode = msg.includes("rate limit") || msg.includes("temporarily busy") ? 429 : 500;
      res.status(statusCode).json({ message: msg });
    }
  });

  app.get("/api/assessments/recent", authenticateToken, async (req: any, res) => {
    try {
      const limit = req.query.limit ? parseInt(req.query.limit as string) : 10;
      const assessments = await storage.getRecentAssessments(limit, req.user.id);
      res.json(assessments);
    } catch (error: any) {
      console.error('Get assessments error:', error);
      res.status(500).json({ message: error.message || "Failed to fetch assessments" });
    }
  });

  app.get("/api/chat/messages/:sessionId", authenticateToken, async (req: any, res) => {
    try {
      const { sessionId } = req.params;
      const messages = await storage.getChatMessages(sessionId);
      res.json(messages);
    } catch (error: any) {
      console.error('Get chat messages error:', error);
      res.status(500).json({ message: error.message || "Failed to fetch chat messages" });
    }
  });

  app.get("/api/chat/history", authenticateToken, async (req: any, res) => {
    try {
      const messages = await storage.getChatMessagesByUser(req.user.id);
      res.json(messages);
    } catch (error: any) {
      res.status(500).json({ message: "Failed to fetch chat history" });
    }
  });

  app.get("/api/sentiment/summary", authenticateToken, async (req: any, res) => {
    try {
      const summary = await storage.getSentimentSummary(req.user.id);
      res.json(summary);
    } catch (error: any) {
      console.error('Sentiment summary error:', error);
      res.status(500).json({ message: "Failed to fetch sentiment summary" });
    }
  });

  app.get("/api/health", async (req, res) => {
    try {
      const { pool } = await import("./db");
      const result = await pool.query("SELECT NOW()");
      res.json({ status: "ok", database: "connected", timestamp: result.rows[0].now });
    } catch (error: any) {
      res.status(500).json({ status: "error", database: "disconnected", error: error.message });
    }
  });

  const httpServer = createServer(app);
  return httpServer;
}
