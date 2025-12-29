const form = document.getElementById("form");
const resultsDiv = document.getElementById("results");

form.onsubmit = async (e) => {
  e.preventDefault();
  resultsDiv.innerHTML = "⏳ Analyzing presentations...";

  const formData = new FormData(form);

  const res = await fetch("/analyze", {
    method: "POST",
    body: formData
  });

  const data = await res.json();
  renderResults(data.results);
};

function renderResults(videos) {
    resultsDiv.innerHTML = "";
  
    videos.forEach(video => {
      const llm = video.llm_results.body_language;
      const team = video.agents.body_language.team_summary;
  
      const videoCard = document.createElement("div");
      videoCard.className = "video-card";
  
      videoCard.innerHTML = `
        <div class="video-header">
          <div class="video-title">${video.video_path.split("\\").pop()}</div>
          <div class="mode-badge">${video.presentation_mode.toUpperCase()}</div>
        </div>
      `;
  
      const personsDiv = document.createElement("div");
      personsDiv.className = "persons";
  
      for (const pid in llm.per_person_scores) {
        const p = llm.per_person_scores[pid];
  
        const personCard = document.createElement("div");
        personCard.className = "person-card";
  
        personCard.innerHTML = `
          <h3>Presenter ${pid}</h3>
          <div class="score">${p.score}</div>
          <div class="label">Body Language Score</div>
  
          <div class="metric"><b>Strengths:</b> ${p.strengths}</div>
          <div class="metric"><b>Improvements:</b> ${p.improvements}</div>
        `;
  
        personsDiv.appendChild(personCard);
      }
  
      videoCard.appendChild(personsDiv);
  
      if (team && Object.keys(team).length > 0) {
        videoCard.innerHTML += `
          <div class="team-summary">
            <b>Team Summary</b><br/>
            Gesture Rate: ${team.team_gesture_rate.toFixed(2)} |
            Posture Stability: ${team.team_posture_stability.toFixed(2)} |
            Head Movement: ${team.team_head_movement.toFixed(2)}
          </div>
        `;
      }
  
      resultsDiv.appendChild(videoCard);
    });
  }
  
const getResultsBtn = document.getElementById("getResultsBtn");

getResultsBtn.onclick = async () => {
  resultsDiv.innerHTML = "📥 Loading saved results...";

  const res = await fetch("/results");
  const data = await res.json();

  if (data.results.length === 0) {
    resultsDiv.innerHTML = "⚠️ No saved results found.";
    return;
  }

  renderResults(data.results);
};
