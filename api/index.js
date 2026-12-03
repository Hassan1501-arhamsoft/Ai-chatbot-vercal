import dns from "node:dns";
import net from "node:net";
import app from "../server/src/app.js";
import { connectDB } from "../server/src/configs/db.js";

dns.setDefaultResultOrder("ipv4first");
if (net.setDefaultAutoSelectFamily) {
  net.setDefaultAutoSelectFamily(false);
}

export default async function handler(req, res) {
  await connectDB();
  return app(req, res);
}
