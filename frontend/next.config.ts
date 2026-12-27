import type { NextConfig } from "next";

// The public website is this same interface exported as static files, showing recorded runs.
const recorded = process.env.NEXT_PUBLIC_RECORDED === "true";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  ...(recorded
    ? { output: "export" as const, trailingSlash: true, basePath: process.env.NEXT_PUBLIC_BASE_PATH ?? "" }
    : {}),
};

export default nextConfig;
