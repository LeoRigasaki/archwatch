// Candidate previews keep publisher rows aligned when a brand asset is unavailable.
const publisherInitials = {
 'Aleph-Alpha': 'AA',
 openbmb: 'OB',
 PaddlePaddle: 'PP',
 RecursiveSI: 'RS',
};
for (const {publisher} of M) {
 if (Object.hasOwn(iconMap, publisher) && D.icons[iconMap[publisher]]) continue;
 const key = 'publisher-fallback:' + publisher;
 const initials = Object.hasOwn(publisherInitials, publisher) ? publisherInitials[publisher]
  : (publisher.match(/[A-Za-z0-9]+/g) || []).slice(0, 2).map(word => word[0]).join('').toUpperCase() || '?';
 const svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
  + '<rect width="24" height="24" rx="6" fill="#eaf0fb"/>'
  + '<text x="12" y="12.5" text-anchor="middle" dominant-baseline="central" '
  + 'font-family="system-ui,sans-serif" font-weight="700" font-size="9" fill="#334968">'
  + initials + '</text></svg>';
 D.icons[key] = 'data:image/svg+xml,' + encodeURIComponent(svg);
 Object.defineProperty(iconMap, publisher, {value: key, configurable: true});
}
