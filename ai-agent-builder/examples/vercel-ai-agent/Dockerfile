# Runtime image for the headless CLI / REPL. Secrets come from env at run time —
# never baked in (.env is excluded via .dockerignore). Single-stage for
# simplicity; for a lean production image, split into a build stage that emits
# dist/ and a runtime stage with `npm ci --omit=dev`.
FROM node:22-slim
WORKDIR /app

# Install deps (incl. the TypeScript devDep used to build), then compile to dist/.
# NODE_ENV is set to production AFTER the build so npm install keeps devDeps.
COPY package.json package-lock.json* ./
RUN npm install
COPY tsconfig.json tsconfig.build.json ./
COPY src ./src
RUN npm run build
ENV NODE_ENV=production

# Drop privileges (the node image ships a non-root `node` user).
USER node

# Default: one-shot headless run. Examples:
#   docker run --rm -e OPENAI_API_KEY=sk-... IMAGE --prompt "hello"
#   docker run --rm IMAGE --prompt "hi" --fake      # no key needed
ENTRYPOINT ["node", "dist/main.js"]
CMD ["--prompt", "hello", "--fake"]
