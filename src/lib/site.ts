export const site = {
  name: 'Purnasai Gudikandula',
  shortName: 'Purnasai',
  url: 'https://purnasai.github.io',
  tagline: 'I build AI systems that read the web reliably.',
  description:
    'Purnasai Gudikandula, Senior Data Scientist at DataWeave. I build AI systems that read websites reliably: extraction, self-healing and web agents.',
  photo: '/images/profile_2026.jpg',
  email: 'purnasaigudikandula@gmail.com',
  location: 'Bengaluru, India',
};

export const navigation = [
  { label: 'Writing', href: '/writing/' },
  { label: 'Work', href: '/work/' },
  { label: 'Projects', href: '/projects/' },
  { label: 'Paper notes', href: '/paper-notes/' },
  { label: 'Learn', href: 'https://purnasai.github.io/sAI_Vault/' },
  { label: 'Resume', href: '/resume/' },
];

export const socialLinks = [
  { label: 'GitHub', href: 'https://github.com/purnasai' },
  { label: 'LinkedIn', href: 'https://www.linkedin.com/in/purnasai-gudikandula/' },
  { label: 'Medium', href: 'https://medium.com/@purnasaigudikandula' },
  { label: 'X', href: 'https://x.com/gpurnasai' },
  { label: 'Email', href: 'mailto:purnasaigudikandula@gmail.com' },
];

// Short labels for the seven parts, the same words the series banners use.
export const seriesTracks = [
  { track: 'Extraction', parts: [1, 2, 3] },
  { track: 'Self-healing', parts: [4, 5, 6] },
  { track: 'Web agent', parts: [7] },
];
export const seriesShortLabels: Record<number, string> = {
  1: 'Learn',
  2: 'Chunk',
  3: 'Trust',
  4: 'Notice',
  5: 'Heal',
  6: 'Check',
  7: 'Agent',
};
