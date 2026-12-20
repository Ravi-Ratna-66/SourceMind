import { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { motion } from "framer-motion";
import { getSignupMode, register } from "../api/client";

export default function RegisterPage({ onAuthed }) {
  const nav = useNavigate();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [inviteCode, setInviteCode] = useState("");
  const [mode, setMode] = useState("open"); // "open" | "invite" | "closed"

  useEffect(() => {
    getSignupMode().then(setMode).catch(() => {}); // on error, let the server decide
  }, []);
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);

  const submit = async (e) => {
    e.preventDefault();
    setError("");
    setPending(true);
    try {
      const user = await register(email, password, inviteCode);
      onAuthed(user);
      nav("/");
    } catch (err) {
      setError(err?.response?.data?.detail || "Could not register.");
    } finally {
      setPending(false);
    }
  };

  return (
    <div className="mx-auto max-w-sm pt-16">
      <motion.div
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
      >
        <h1 className="font-display text-3xl font-semibold tracking-tight text-ink">
          Create your library
        </h1>
        <p className="mt-2 text-sm text-ink-soft">
          Your sources are private to your account.
        </p>

        {mode === "closed" ? (
          <p className="mt-8 rounded-lg border border-line bg-paper px-4 py-3 text-sm text-ink-soft">
            Registration is currently closed. If you already have an account,{" "}
            <Link to="/login" className="text-emerald underline">log in</Link>.
          </p>
        ) : (
        <form onSubmit={submit} className="mt-8 space-y-4">
          <div>
            <label className="eyebrow mb-1.5 block text-ink-faint">Email</label>
            <input
              type="email"
              required
              autoFocus
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="w-full rounded-lg border border-line bg-paper px-3 py-2.5 text-sm text-ink placeholder:text-ink-faint focus:border-emerald focus:outline-none"
              placeholder="you@example.com"
            />
          </div>
          <div>
            <label className="eyebrow mb-1.5 block text-ink-faint">Password</label>
            <input
              type="password"
              required
              minLength={8}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full rounded-lg border border-line bg-paper px-3 py-2.5 text-sm text-ink placeholder:text-ink-faint focus:border-emerald focus:outline-none"
              placeholder="at least 8 characters"
            />
          </div>

          {mode === "invite" && (
            <div>
              <label className="eyebrow mb-1.5 block text-ink-faint">Invite code</label>
              <input
                type="text"
                required
                value={inviteCode}
                onChange={(e) => setInviteCode(e.target.value)}
                className="w-full rounded-lg border border-line bg-paper px-3 py-2.5 text-sm text-ink placeholder:text-ink-faint focus:border-emerald focus:outline-none"
                placeholder="from whoever invited you"
              />
            </div>
          )}

          {error && <p className="text-xs text-coral">{error}</p>}

          <motion.button
            whileTap={{ scale: 0.97 }}
            type="submit"
            disabled={pending}
            className="w-full rounded-lg bg-ink px-4 py-2.5 text-sm font-semibold text-paper transition-colors hover:bg-emerald disabled:opacity-50"
          >
            {pending ? "Creating account…" : "Create account"}
          </motion.button>
        </form>
        )}

        <p className="mt-6 text-center text-sm text-ink-faint">
          Already have an account?{" "}
          <Link to="/login" className="text-emerald underline">
            Log in
          </Link>
        </p>
      </motion.div>
    </div>
  );
}
