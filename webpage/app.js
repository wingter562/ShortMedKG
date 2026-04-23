const chat = document.getElementById("chat");
const input = document.getElementById("question");
const sendBtn = document.getElementById("sendBtn");
const statusEl = document.getElementById("status");
const useLlm = document.getElementById("useLlm");

function appendMessage(role, text) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = text;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

function formatAssistant(data) {
  if (data.llm_answer) {
    return data.llm_answer;
  }
  if (Array.isArray(data.results) && data.results.length > 0) {
    const lines = data.results.map((r) => `• (${r.predicate}, ${r.object})`);
    return `找到 ${data.results.length} 条关系：\n` + lines.join("\n");
  }
  return "知识图谱暂无相关数据。";
}

async function sendQuestion() {
  const question = input.value.trim();
  if (!question) return;
  appendMessage("user", question);
  input.value = "";
  statusEl.textContent = "查询中...";
  sendBtn.disabled = true;

  try {
    const resp = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        use_llm: useLlm.checked,
      }),
    });
    const payload = await resp.json();
    if (!payload.ok) {
      appendMessage("assistant", payload.error || "请求失败");
    } else {
      appendMessage("assistant", formatAssistant(payload.data));
    }
  } catch (err) {
    appendMessage("assistant", "请求异常：" + err.message);
  } finally {
    statusEl.textContent = "";
    sendBtn.disabled = false;
  }
}

sendBtn.addEventListener("click", sendQuestion);
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendQuestion();
  }
});
