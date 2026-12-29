(function () {
  var input = document.getElementById("concept-search"),
    category = document.getElementById("concept-category");
  if (!input || !category) return;
  var cards = [].slice.call(document.querySelectorAll(".guide-grid>li"));
  function filter() {
    var term = input.value.trim().toLowerCase(),
      n = 0;
    cards.forEach(function (card) {
      var match =
        (!term || card.dataset.concept.indexOf(term) >= 0) &&
        (!category.value || card.dataset.category === category.value);
      card.hidden = !match;
      if (match) n++;
    });
    document.getElementById("concept-count").textContent = n + " guides";
    document.getElementById("concept-empty").hidden = n > 0;
  }
  input.addEventListener("input", filter);
  category.addEventListener("change", filter);
})();
