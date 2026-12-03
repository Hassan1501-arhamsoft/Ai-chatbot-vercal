import express from "express";
import cors from 'cors';
import chatRoutes from './routes/chat.routes.js'
import conversationRoutes from './routes/conversation.routes.js'
import authRoutes from './routes/auth.routes.js'
import helmet from "helmet"
import cookieParser from "cookie-parser";
const app = express();
app.use(cookieParser());

app.use(helmet());
const allowedOrigins = [
    "http://localhost:5173",
    (process.env.CLIENT_URL || "").replace(/\/$/, ""),
].filter(Boolean);

const corsOptions = {
    origin: (origin, callback) => {
        if (
            !origin ||
            allowedOrigins.includes(origin) ||
            /^https:\/\/client-.*-arhamsoft\.vercel\.app$/.test(origin)
        ) {
            return callback(null, true);
        }
        return callback(new Error(`CORS blocked origin: ${origin}`));
    },
    credentials: true,
    methods: ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allowedHeaders: ["Content-Type", "Authorization"],
};

app.use(cors(corsOptions));
app.options("*", cors(corsOptions));
app.use(express.json());
app.use(express.urlencoded({ extended: true }));
app.use("/api/chat", chatRoutes);
app.use("/api/conversations", conversationRoutes);
app.use("/api/auth", authRoutes);

export default app;